"""Direct structural ablation with independent log seeds and an out-of-class control."""

import json
from pathlib import Path
from random import Random
from statistics import mean

from blackout.contrarian import design, expected, fit_counts, theoretical
from blackout.identify import identify
from blackout.pulses import evidence


def run():
    theory = theoretical()
    rows = []
    for s in range(32):
        truth, key = design(350 + s)
        for n in (64, 256, 1024, 4096):
            for shared in (False, True):
                log_seed = 71 if shared else 1000 + s
                counts = evidence(truth, Random(log_seed), n)
                result = identify(counts)
                plan = result["first_fit"]
                scores = {
                    "world": 350 + s,
                    "log": log_seed,
                    "n": n,
                    "conditional": result["status"],
                    "supported_templates": result["hypotheses"],
                    "observed": result["distinct_observed"],
                    "first_fit": float(expected(truth, plan["policy"])),
                }
                if result["status"] == "unique":
                    signs = [[0 if w == 0 else (1 if w > 0 else -1) for w in r] for r in truth]
                    if (
                        result["recovered_signs"] != signs
                        or abs(scores["first_fit"] - theory["quantum"]) > 1e-10
                    ):
                        raise AssertionError("invalid identification")
                if not shared:
                    fitted = fit_counts(counts)
                    scores["program"] = float(expected(truth, fitted["policy"]))
                    scores["timing"] = fitted["times"] == key
                rows.append(scores)
    summary = []
    for n in (64, 256, 1024, 4096):
        pop = [r for r in rows if r["n"] == n and r["log"] != 71]
        common = [r for r in rows if r["n"] == n and r["log"] == 71]
        data = dict(
            episodes=n,
            program_mean=mean(r["program"] for r in pop),
            program_above_fixed=sum(r["program"] > theory["fixed_ns_upper"] for r in pop),
            schedule_recovered=sum(r["timing"] for r in pop),
            first_consistent_optimal=sum(abs(r["first_fit"] - theory["quantum"]) < 1e-10 for r in pop),
            common_seed_first_optimal=sum(
                abs(r["first_fit"] - theory["quantum"]) < 1e-10 for r in common
            ),
            unique=sum(r["conditional"] == "unique" for r in pop),
        )
        print(data, flush=True)
        summary.append(data)
    contradiction = []
    for s in range(32):
        truth, _ = design(350 + s, scale=6, fill=1)
        for n in (64, 256, 1024):
            result = identify(evidence(truth, Random(1000 + s), n))
            contradiction.append({"seed": 350 + s, "n": n, "conditional": result["status"]})
    print(
        "rejected dense",
        [
            (n, sum(r["conditional"] == "contradiction" and r["n"] == n for r in contradiction))
            for n in (64, 256, 1024)
        ],
    )
    return dict(summary=summary, cases=rows, dense_control=contradiction)


if __name__ == "__main__":
    Path("results/identification.json").write_text(json.dumps(run(), indent=2) + "\n")
