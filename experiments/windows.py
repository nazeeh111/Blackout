"""Challenge deadline separation with calendar overlap and archived point estimates."""

from __future__ import annotations

import json
from fractions import Fraction as F
from math import isqrt
from pathlib import Path

from blackout.windows import P, design, from_calibration


def read(path):
    return json.loads(Path(path).read_text())


def reference():
    """A timing counterexample. This schedule was never run in Zurich."""
    counts = read("data/zurich.json")["counts"]
    score = (
        sum(F(b + c if i == 1 else a + d, a + b + c + d) for i, (a, b, c, d) in enumerate(counts)) / 4
    )
    point = int(P * score)
    response = 107400
    isolation = 109489
    # Exact strict threshold m > d / (q - 3/4); endpoints are closed.
    excess = 4 * score - 3
    m = (isqrt(2 * excess.denominator**2) - excess.denominator) // excess.numerator + 1
    duration = response + (m - 1) * (response + 1)
    spec = {
        "format": "blackout.windows/1",
        "isolation_ps": isolation,
        "windows": [[t, t + response, point, 1] for t in range(0, 180 * m, 180)],
    }
    return dict(
        archive_expected=str(score),
        no_new_run=True,
        slots=m,
        min_horizon_ps=duration + 1,
        one_way_m=F(duration + 1, P) * 299792458,
        schedule=design(spec),
    )


def main():
    calibration = read("examples/memory/calibration.json")
    examples = [
        from_calibration(calibration, slack) for slack in (0, 29999, 30000, 40000, 145000, 850000)
    ]
    z = reference()
    z["one_way_m"] = str(z["one_way_m"])
    report = dict(archival_model=z, fitted=examples)
    Path("examples/windows.json").write_text(json.dumps(z["schedule"]["spec"], indent=2) + "\n")
    Path("results/windows.json").write_text(json.dumps(report, indent=2) + "\n")
    for ex in examples:
        case = ex["proof"]["optimized"]
        print(
            ex["extra_ps"],
            "ps, slots",
            [ex["receiver"][i]["slot"] for i in case["uniform_indices"]],
            "fit advantage",
            case["margin_lower"] / P,
        )
    print(
        "Hypothetical: slots",
        z["slots"],
        "minimum idealized distance",
        float(F(z["one_way_m"])),
        "packed depth",
        z["schedule"]["given"]["covered_weight"],
    )


if __name__ == "__main__":
    main()
