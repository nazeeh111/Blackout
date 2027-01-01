"""Learn which measurement can justify a small three-qubit circuit update.

Run with 'python examples/validation.py --out decision-lab'. No device is used.
The simulated measurement callback can be replaced by an instrument adapter.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from blackout import Circuit, Lab, Shadows, Update, Validation, verify_deployment


def simulate(basis, n, rng, defect):
    """Bell-pair eigenstates with a separate Z-polarized qubit."""
    # Joint XX and ZZ eigenvalues vary independently with the defect rate.
    # For a Bell state YY = -XX*ZZ. Single-site results are individually fair.
    probs = np.zeros(8)
    for a in (1, -1):
        for b in (1, -1):
            weight = (defect if a < 0 else 1 - defect) * (defect if b < 0 else 1 - defect)
            correlation = (a, -a * b, b)[basis[0]] if basis[0] == basis[1] else 0
            last = -0.5 * a * b if basis[2] == 2 else 0
            for k in range(8):
                pair = 1 - 2 * ((k ^ (k >> 1)) & 1)
                sign = 1 - 2 * (k >> 2)
                probs[k] += weight * (1 + pair * correlation) * (1 + sign * last) / 8
    counts = rng.multinomial(n, probs)
    return {format(i, "03b"): int(c) for i, c in enumerate(counts) if c}


def run(root, *, seed=5071, defect=0.0):
    if not 0 <= defect <= 0.5:
        raise ValueError("Use a defect rate between zero and one half")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng([seed, 0])
    settings = [(0, 0, 2), (2, 2, 2)]
    history = Shadows.from_qiskit(
        [simulate(x, 24, rng, defect) for x in settings],
        settings,
        source=f"simulated-pair-{seed}-{defect}",
        run="pilot",
        provenance="simulation",
    )
    history.save(root / "source.npz")
    update = Update.between(
        history.source,
        Circuit(3),
        Circuit(3).y(0).x(2),
        {"X0 X1": 0.25, "Z0 Z1": -0.25, "Y0 Y1 Z2": 0.005},
    )
    update.save(root / "proposed.json")
    controls = dict(budget=1_000_000, batch=1_000_000, anytime=True)
    cold = Lab.empty(3, source=history.source, provenance="simulation", **controls)
    price = cold.power(cold.compare(update, anchors=()), gain=0.005)
    cold.verify(price)
    price.save(root / "fixed-price.json")

    lab = Lab(history, **controls)
    gain = lab.compare(update, anchors=())
    # Disable the automatic choice of extra anchor terms in this example
    # so the retained group is exactly the three commuting generators.
    test = lab.validation(gain, gain=0.005, early=4096, balanced=131072, seed=seed)
    checkpoint = root / "check.json"
    test.ask()
    test.save(checkpoint)

    def acquire(job):
        # The token makes this CPU example idempotent. On hardware look
        # up the instrument job before repeating an interrupted call.
        stream = np.random.default_rng([seed, 1, int(job.token, 16)])
        counts = simulate(job.basis, job.shots, stream, defect)
        return job.reply(counts, job=job.token)

    # The learner may move to a different process while the device is away.
    test = Validation.load(checkpoint, Shadows.load(root / "source.npz"))
    test.run(acquire, checkpoint=checkpoint)
    lab = test.lab
    lab.save(root / "study.json")
    status, reason = test.decision()
    lab.verify(reason)
    reason.save(root / "decision.json")
    designs = []
    for index, doc in enumerate(test.proofs, 1):
        designs.append(lab.verify(doc)["checked"])
        (root / f"design-{index}.json").write_text(
            json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
    chosen = update.select(lab, anchors=())
    folder = chosen.export(root / "deploy")
    report = verify_deployment(folder, lab=lab)
    return dict(
        simulation=True,
        hardware_submissions=0,
        decision=status,
        selected=report["selected"],
        full_fixed_cap=price.shots,
        designs=designs,
        charged=lab.costs,
        gain_interval=[chosen.comparison.lower, chosen.comparison.upper],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=5071)
    parser.add_argument("--defect", type=float, default=0.0)
    args = parser.parse_args()
    print(json.dumps(run(args.out, seed=args.seed, defect=args.defect), indent=2))
