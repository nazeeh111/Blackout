"""Locked-split schedule learning experiment."""

import json
from pathlib import Path
from random import Random

from blackout.game import classical
from blackout.pulses import axes, budget_summary, controls, exact_score, fit, geometry, instrument


def drift(world, rng, amplitude):
    return {
        k: [[v + rng.randint(-amplitude, amplitude) for v in r] for r in a]
        for k, a in world.items()
        if k != "exposure"
    } | {"exposure": world["exposure"]}


def experiment(world, name, levels):

    m = instrument(world)
    checks = controls(m)
    print(checks, flush=True)
    runs = []
    winner = None
    for seed in range(8):
        train, p, curve = fit(m, seed)
        row = {"seed": seed, "train": train, "trace": curve, **budget_summary(m, p)}
        print(seed, row["score"], row["left"], row["right"], flush=True)
        runs.append(row)
        # Deploy the seed chosen before running any evaluations.
        if seed == 0:
            winner = p
    transfer = []
    rng = Random(920)
    for severity in levels:
        for case in range(24):
            held = instrument(drift(world, rng, severity))
            transfer.append(
                dict(
                    drift=severity,
                    index=case,
                    classical=float(classical(held).rate),
                    frozen=float(exact_score(held, winner)),
                )
            )
    result = {
        "geometry": world,
        "matrix": m,
        "controls": checks,
        "seeds": runs,
        "episodes_per_seed": 6000,
        "deployed": 0,
        "policy": [axes(rules) for rules in winner],
        "transfer": transfer,
    }
    print(
        "transfer",
        [(s, sum(r["frozen"] > r["classical"] for r in transfer if r["drift"] == s)) for s in levels],
    )
    Path(f"results/{name}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    experiment(geometry(), "pilot", (1, 4, 10))
    design = json.loads(Path("results/physical.json").read_text())
    experiment(design["world"], "pulses", (4, 20, 60))
