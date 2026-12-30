"""A one-wire consistency check on published Kolkata shadow summaries.

No raw data or fresh QPU. The prefix estimate comes from the PennyLane
tutorial and the full mean from the public dataset guide. Subtraction
requires that the two summaries use the same revision and ordering.
Sources and licensing are in docs/data.md.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from blackout import Circuit, Optimizer


def signed_total(text, shots, digits):
    """Resolve the integer sign sum only if the quoted rounding is unambiguous."""
    scale = Fraction(shots, 3)
    middle = scale * Fraction(text)
    radius = scale / (2 * 10**digits)
    nearest = round(middle)
    if abs(nearest - middle) > radius or abs(nearest - middle) + radius >= 1:
        raise ValueError("Display precision cannot establish a unique signed sum")
    return nearest


def run():
    # For qubit zero of input zero the published shadow density has
    # upper diagonal .3689 and off-diagonal -.3108 + .2724 i.
    # A four-decimal entry implies a +/- .0001 Bloch-coordinate window.
    prefix = 10000
    n = 280500
    z0 = signed_total("-.2622", prefix, 4)
    full = signed_total("-.26416043", n, 8)
    xyz = np.array([[-0.6216, -0.5448, 3 * z0 / prefix]])
    held = 3 * (full - z0) / (n - prefix)
    # Purify a measured one-qubit marginal with a single auxiliary qubit.
    circuit = Circuit(2).ry(0, "mix").cx(0, 1).ry(0, "tilt").rz(0, "phase")
    compiled = circuit.compile(["X0", "Y0", "Z0"])
    inputs = np.array([[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]])
    obj = compiled.match(inputs, xyz)
    fit = Optimizer(obj, [0.6, 1.7, -2.0]).run(80)
    prediction = compiled.predict(fit.angles, obj.moments)[0]
    return circuit.bound(fit.angles), dict(
        kind="published marginal summaries only",
        assumption="same underlying file revision and shot order",
        input=0,
        wire=0,
        prefix=prefix,
        all_shots=n,
        remaining=n - prefix,
        prefix_z_signed=z0,
        all_z_signed=full,
        predicted=prediction.tolist(),
        implied_remainder_z=held,
        absolute_z_difference=abs(float(prediction[2]) - held),
        training=fit.report(),
        fresh_queries=0,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="New directory for a circuit and summary")
    args = p.parse_args()
    circuit, report = run()
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "purification.qasm").write_text(circuit.qasm(measure=False), encoding="utf8")
        (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
