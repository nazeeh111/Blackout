"""Train a binary quantum detector off-device and check a held-out change.

The two sources emit opposite, noisy single-qubit states. Equal class priors.
Teachers supply labeled Pauli logs. At inference the device gets one new copy
without a class label. One bit is its classification. No hardware is contacted.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from blackout import Circuit, Optimizer, Shadows
from blackout.shadows import compare


def detector():
    return Circuit(1).rz(0, "phase").ry(0, "tilt")


def capture(bloch, shots, rng, run, source):
    """An explicit CPU data source. The trainer sees only settings and bits."""
    basis = rng.integers(0, 3, size=shots)
    bits = rng.random(shots) > (1 + bloch[basis]) / 2
    return Shadows(
        bits.astype(int)[:, None], basis[:, None], source=source, run=run, provenance="simulation"
    )


def train(training):
    """Minimize average signed classification error, up to a constant."""
    prog = detector().compile("Z0")
    moments = np.stack([q.moments(prog.words) for q in training])
    objective = prog.energy(moments, weights=[[-0.25], [0.25]])
    # The same objective also works with loss = objective.torch().
    fit = Optimizer(objective, [0.4, -0.85]).run(80)
    return fit, objective


def run(seed=341, shots=4096, destination=None):
    rng = np.random.default_rng(seed)
    t = np.array([0.62, -0.38, 0.25])
    train_logs = [capture(x, shots, rng, f"train-{i}", f"source-{i}") for i, x in enumerate((t, -t))]
    fit, loss = train(train_logs)
    angle = fit.angles
    # Analytic alternative, learned from exactly the same measurements.
    estimates = np.array([q.moments(["X0", "Y0", "Z0"]) for q in train_logs])
    vector = estimates[0] - estimates[1]
    unit = vector / np.linalg.norm(vector)
    axis = np.eye(3)[np.argmax(abs(vector))] * np.sign(vector)
    best_fixed = [-math.atan2(axis[1], axis[0]), -math.acos(axis[2])]
    change = loss.change(best_fixed, angle)
    # The two components of the simple learned readout and our trained
    # circuit are frozen before the disjoint audit histograms are generated.
    audit = [capture(x, shots, rng, f"audit-{i}", f"source-{i}") for i, x in enumerate((t, -t))]
    decision = compare(change, audit, method="frozen")
    model = detector().bound(angle if decision.status == "better" else best_fixed)
    if destination:
        path = Path(destination)
        path.mkdir(parents=True, exist_ok=False)
        (path / "classify.qasm").write_text(model.qasm(), encoding="utf8")
        (path / "audit.json").write_text(json.dumps(decision.dump(), indent=2) + "\n", encoding="utf8")
    truth = loss.model.moments([[t], [-t]])
    exact = loss.model.energy(truth, weights=[[-0.25], [0.25]])
    return dict(
        kind="one-copy CPU simulation",
        class_probabilities=[0.5, 0.5],
        train_shots=sum(q.cost for q in train_logs),
        audit_shots=sum(q.cost for q in audit),
        selected="trained" if decision.status == "better" else "fixed",
        independent_gain=decision.dump(),
        optimizer=fit.report(),
        trained_accuracy=0.5 - exact(angle),
        fixed_axis_accuracy=0.5 - exact(best_fixed),
        analytical_learned_axis=0.5 + 0.5 * float(unit @ t),
        best_known_state=0.5 + 0.5 * float(np.linalg.norm(t)),
        fresh_queries=0,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    print(json.dumps(run(destination=args.out), indent=2))
