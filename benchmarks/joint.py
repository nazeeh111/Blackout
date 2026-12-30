"""Exact design comparison. No simulated outcomes except stated calibration examples."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from blackout import Designer
from blackout.verify import check


def run():
    target = 0.00100001
    entries = []
    for mode, s, calibration, plus in [
        ("product", 1.0, 0, None),
        ("bell", 1.0, 0, None),
        ("bell", 0.95, 0, None),
        ("bell", 0.95, 256, 128),
        ("bell", 0.95, 256, 230),
        ("bell", 0.78, 256, 230),
        ("bell", 0.95, 1024, 920),
    ]:
        # A fixed-horizon independent YY readout with unit sensitivity,
        # using a one-sided 99% Hoeffding lower bound. The upper endpoint
        # is the physical maximum. These count inputs are scenarios only.
        low = (
            -1.0
            if not calibration
            else max(-1.0, 2 * plus / calibration - 1 - math.sqrt(2 * math.log(100) / calibration))
        )
        solver = Designer(np.zeros((4, 4)), np.eye(2), mode=mode, sensitivity=s, yy=(low, 1.0))
        choice = solver.minimum(target, limit=10000)
        verification = check(solver.certificate(choice, target=target))
        if not verification["minimum_for_target"]:
            raise ArithmeticError("No strict predecessor proof")
        entries.append(
            dict(
                mode=mode,
                sensitivity=s,
                lower_yy=low,
                calibration_shots=calibration,
                plus=plus,
                measurement_shots=choice.shots,
                total=calibration + choice.shots,
                upper_variance=verification["variance_upper"],
                predecessor_lower=verification["predecessor_lower"],
            )
        )
    return dict(
        kind="fixed design and illustrative calibration outcomes",
        fresh_hardware_queries=0,
        target_variance=target,
        contrast="ZZ + XX",
        cases=entries,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    dest = p.parse_args().out
    result = run()
    print([(r["mode"], r["sensitivity"], r["total"]) for r in result["cases"]])
    if dest:
        with dest.open("x") as stream:
            json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
