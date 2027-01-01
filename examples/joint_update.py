"""Compare two detectors, collect only the needed simulated copies, and retask.

Run 'python examples/joint_update.py --out pair-lab'. No credentials needed.
Only the simulated instrument receives the true state probabilities.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from blackout import Circuit, Lab, Update, verify_deployment


def instrument(source, disagreement, effect, seed):
    if not abs(effect) <= disagreement <= 1:
        raise ValueError("A signed average cannot exceed the disagreement rate")
    m, d = disagreement, effect
    probabilities = [(1 - m) / 2, (m - d) / 2, (m + d) / 2, (1 - m) / 2]

    def acquire(job):
        expected = [["cx", 0, 1], ["h", 0]]
        if job.source != source or job.circuit().serialize()["ops"] != expected:
            raise ValueError("This sampler implements one fixed Bell readout")
        # Same token, same simulated job. A hardware adapter must instead
        # look up the existing provider ID before submitting anything.
        rng = np.random.default_rng([seed, job.offset])
        samples = rng.multinomial(job.shots, probabilities)
        counts = {format(i, "02b"): int(n) for i, n in enumerate(samples) if n}
        return job.reply(counts, job="simulation-" + job.token)

    return acquire


def run(out, source, acquire, *, chunk=512):
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    lab = Lab.empty(
        2, source=source, provenance="simulation", anytime=True, batch=500000, budget=500000
    )
    lab.initial.save(root / "source.npz")

    # Loss is minus half the final ZZ. Conjugating by H on both sites
    # changes ZZ into XX, so the exact signed gain is (XX-ZZ)/2.
    update = Update.between(source, Circuit(2), Circuit(2).h(0).h(1), {"Z0 Z1": -0.5})
    update.save(root / "proposal.json")
    q = lab.compare({"X0 X1": 0.5, "Z0 Z1": -0.5})
    # Sensitivity analysis only. This narrow assumption is never used for
    # collecting the test below, which starts without a rate forecast.
    narrow = lab.joint(q, gain=0.01, disagreement=0.01)
    narrow.save(root / "one-percent.json")
    prices = lab.verify(narrow)

    plan = lab.joint(q, gain=0.01, adaptive=True)
    plan.save(root / "adaptive.json")
    forecast = []
    for ceiling in (0.01, 0.05, 1.0):
        schedule = plan.schedule(chunk=chunk, overhead=8, entangler=1, disagreement=ceiling)
        report = lab.verify(schedule)
        schedule.save(root / f"scenario-{round(100 * ceiling)}.json")
        forecast.append(
            dict(disagreement=ceiling, expected_upper=report["signal"]["mean_additional_cost_upper"])
        )
    # Commit once, before seeing any outcomes. Save and reconstruct the
    # entire pending experiment before the first physical callback.
    ticket = lab.start(plan)
    path = lab.save(root / "pending.json")
    (root / "measure.qasm").write_text(ticket.qasm(), encoding="utf8")
    lab = Lab.load(path, lab.initial, expected=ticket.token)
    receipt = schedule.collect(lab.pending, acquire, directory=root / "jobs")
    result = lab.resume(receipt)
    lab.verify(result)
    lab.save(root / "study.json")
    chosen = update.select(lab)
    selection = chosen.export(root / "selection")
    selected = verify_deployment(selection, lab=lab)["selected"]
    # Disconnect and ask for a third observable on the same source.
    offline = Lab.load(root / "study.json", lab.initial)
    third = offline.compare({"Y0 Y1": 1}, anchors=())
    third.save(root / "another-task.json")
    offline.verify(third)
    return dict(
        source=source,
        provenance="simulation",
        submitted=0,
        conditional_example=dict(
            local=prices["nominal_fresh_local_minimum"], joint=prices["nominal_fresh_joint_minimum"]
        ),
        adaptive_cap=plan.shots,
        priced_scenarios=forecast,
        actual_costs=lab.costs,
        selected=selected,
        interval=[result.lower, result.upper],
        offline_yy=[third.lower, third.upper],
        extra_attempts_to_retask=offline.costs["total"] - lab.costs["total"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=5461)
    p.add_argument("--disagreement", type=float, default=0.05, help="Hidden simulator rate")
    p.add_argument("--effect", type=float, default=0.01, help="Hidden simulator gain")
    p.add_argument("--chunk", type=int, default=512)
    args = p.parse_args()
    source = f"pair-{args.seed}-{args.disagreement}-{args.effect}"
    print(
        json.dumps(
            run(
                args.out,
                source,
                instrument(source, args.disagreement, args.effect, args.seed),
                chunk=args.chunk,
            ),
            indent=2,
        )
    )
