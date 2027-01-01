"""Verify the published copy and gate caps without importing Blackout or NumPy."""

import json
import runpy
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# A mathematically correct but weaker certificate would not reproduce the table.
ROWS = (
    (6000, None, None),
    (6164, 6117, 6164),
    (10000, 5918, 5965),
    (20000, 5397, 5445),
    (50000, 3846, 3885),
    (100000, 1255, 1277),
    (124109, 0, 0),
)
TERMS = {"X0 X1": 0.5, "Z0 Z1": -0.5}
RISK, POWER = F(1, 80), F(9, 10)
GAIN, RATE = F(1, 100), F(1, 20)


def decimal_endpoints(audit, plan):
    """Also check the literal percentages, independent of binary float parsing."""
    rule = plan["local"]
    n, k, t = rule["shots"], rule["critical"], rule["tie"]
    null, alt = F(1, 2), (1 + GAIN) / 2
    bound = audit["_rule_bound"]
    if n != 124109 or bound(n, null, k, t, True) > RISK or bound(n, alt, k, t, False) < POWER:
        raise ValueError("Local rule misses the exact decimal risks")
    audit["_less_power"](n - 1, null, alt, rule["prior"], RISK, POWER)

    # Recheck the pure joint feasibility table and collective exclusion.
    job = dict(plan["batch"], alpha=RISK)
    paired = dict(plan, batch=job, disagreement=RATE, miss=1 - POWER)
    if job["shots"] != 6164 or audit["_matched_power"](paired, GAIN, F(0)) != 6129:
        raise ValueError("Different paired endpoint")


def decimal_row(audit, row, adjustment):
    n, j = row["copies"], row["excluded"]
    if j is not None:
        lam = F(row["multiplier"])
        ceiling = audit["_gate_power"](n, j, RATE, GAIN, F(0), lam, tuple(row["bounds"]))
        if ceiling + lam * RISK >= POWER:
            raise ValueError("Gate exclusion fails at the exact decimal risks")
    mix = row["hybrid"]
    if mix is not None:
        paired = mix["paired"]
        local = n - paired
        levels = audit["_levels_table"](mix["levels"], local, adjustment, RISK)
        power = audit["_hybrid_power"](
            local, paired, GAIN, RATE, F(0), adjustment, levels, tuple(mix["starts"])
        )
        if power < POWER:
            raise ValueError("Mixed rule misses the exact decimal power target")


def verify(data):
    plan = data["design"]
    q = plan["comparison"]["question"]
    grid = data["grid"]
    if (
        data["format"] != "blackout.gate-curve/1"
        or plan["gain"] != 0.01
        or plan["disagreement"] != 0.05
        or plan["miss"] != 0.1
        or plan["condition"] != "assumed"
        or plan["batch"]["alpha"] != 0.0125
        or plan["batch"]["tv"] != 0
        or plan["batch"]["calibration_shots"] != 0
        or plan["batch"]["wires"] != 2
        or q["offset"] != 0
        or q["margin"] != 0
        or dict(q["terms"]) != TERMS
        or dict(plan["batch"]["terms"]) != TERMS
        or tuple((r["copies"], r["floor"], r["sufficient"]) for r in grid) != ROWS
    ):
        raise ValueError("Different published gate frontier")
    audit = runpy.run_path(str(ROOT / "src/blackout/audit.py"))
    results = []
    for row, expected in zip(grid, ROWS, strict=True):
        if "design" in row or row["format"] != "blackout.gates/1":
            raise ValueError("Different design or witness")
        info = audit["check"](dict(row, design=plan))
        if (
            info["copy_cap_impossible"] != (row["copies"] == 6000)
            or (info["copies"], info["minimum_gates_lower"], info["sufficient_gates"]) != expected
        ):
            raise ValueError("Published gate endpoints not established")
        results.append(info)
    decimal_endpoints(audit, plan)
    adjustment = audit["_matched_contract"](plan["batch"])
    for row in grid:
        decimal_row(audit, row, adjustment)
    return results


if __name__ == "__main__":
    for entry in verify(json.loads((ROOT / "results/gates.json").read_text(encoding="utf8"))):
        print(entry["copies"], entry["minimum_gates_lower"], entry["sufficient_gates"])
