"""Check the paired-power study and prices with Python's standard library."""

from __future__ import annotations

import argparse
import json
import math
import runpy
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("choice", "fixed", "sequential")
GROUPS = ("rare", "shifted", "noise", "full", "empty")


def require(ok, why):
    if not ok:
        raise ValueError(why)


# Exact endpoints quoted in docs/matched.md. Each must also pass the audit.
BRACKETS = (
    (2308, 2348),
    (6129, 6164),
    (12368, 12395),
    (31003, 31029),
    (124109, 124109),
    (3625, 3952),
    (9588, 9860),
    (19328, 19595),
    (48447, 48727),
    (193920, 194311),
)


def bracket_table(table):
    check = runpy.run_path(str(ROOT / "src/blackout/audit.py"))["check"]
    results = []
    require(len(table) == len(BRACKETS), "missing paired quotes")
    for i, design in enumerate(table):
        tv = 0.0005 if i >= 5 else 0.0
        rate = (0.02, 0.05, 0.1, 0.25, 1.0)[i % 5]
        out = check(design)
        lower = out["noisy_copy_lower" if tv else "nominal_fresh_joint_lower"]
        n = out["joint_sufficient"]
        require(
            out["test"] == "matched"
            and out["condition"] == "assumed"
            and out["affordable"]
            and out["nominal_fresh_local_minimum"] == 124109
            and design["disagreement"] == rate
            and design["gain"] == 0.01
            and design["miss"] == 0.1
            and design["batch"]["alpha"] == 0.0125
            and design["batch"]["tv"] == tv
            and design["comparison"]["costs"]["total"] == 0
            and design["comparison"]["question"]["approximation"] == 0
            and dict(design["batch"]["terms"]) == {"X0 X1": 0.5, "Z0 Z1": -0.5}
            and dict(design["comparison"]["question"]["terms"]) == {"X0 X1": 0.5, "Z0 Z1": -0.5}
            and (lower, n) == BRACKETS[i]
            and out["entanglers_per_copy"] == 1,
            "different hypotheses, sources or unproved paired bound",
        )
        results.append(dict(tv=tv, rate=rate, lower=lower, cap=n))
    return results


def ceiling(plus, tv):
    """Invert the upper Y-parity endpoint, separately from the acquisition."""
    n = 2048
    require(type(plus) is int and 0 <= plus <= n, "pilot count")
    y = plus / n
    if plus == n:
        return 1.0
    left, right = y, 1.0
    for _ in range(50):
        z = (left + right) / 2
        if z >= 1:
            break
        kl = (1 - y) * math.log((1 - y) / (1 - z)) + (y * math.log(y / z) if y else 0)
        if n * kl > math.log(16 * 6 * 9 * math.sqrt(n) / 0.05):
            right = z
        else:
            left = z
    return min(1.0, right + tv)


@lru_cache(maxsize=512)
def check_power(n, r, tv):
    """Independent numerical sanity check without search bands.

    Advance both binomial tails at the moving fair-coin critical value.
    This check is for empirical study rows, not a substitute for the
    integer proof emitted by a lab. Full disagreement uses a direct sum.
    """
    alpha = 0.0125 - 2.0**-38
    a = 2 * tv + 1e-8
    d = (0.01 - 2 * tv - a) / (1 + a)
    c = (r + a) / (1 + a)
    p = 0.5 * (1 + d / c)
    require(0 < d <= c <= 1 and type(n) is int and 0 < n <= 300000, "unsupported paired test")
    if c == 1:
        result = 0.0
        # Accumulate from the mode out in log space at the relevant tail.
        used = 0.0
        for k in range(min(n, math.ceil(n * 0.5 + 9 * math.sqrt(n))), n // 2, -1):
            b = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            null = math.exp(b - n * math.log(2))
            result += min(1.0, (alpha - used) / null) * math.exp(
                b + k * math.log(p) + (n - k) * math.log1p(-p)
            )
            used += null
            if used >= alpha:
                break
        return result
    j = 0
    null_tail = alt_tail = 0.0
    null_atom = alt_atom = 1.0
    terms = []
    for k in range(1, min(n, int(n * c + 14 * math.sqrt(n * c * (1 - c)) + 100)) + 1):
        null_tail += 0.5 * null_atom
        alt_tail += p * alt_atom
        if null_tail > alpha:
            j += 1
            null_atom *= 0.5 * k / j
            alt_atom *= p * k / j
            null_tail -= null_atom
            alt_tail -= alt_atom
        else:
            null_atom *= 0.5 * k / (k - j)
            alt_atom *= (1 - p) * k / (k - j)
        mix = max(0.0, min(1.0, (alpha - null_tail) / null_atom))
        b = math.lgamma(n + 1) - math.lgamma(n - k + 1) - math.lgamma(k + 1)
        mass = math.exp(b + k * math.log(c) + (n - k) * math.log1p(-c))
        terms.append(mass * (alt_tail + mix * alt_atom))
    return math.fsum(terms)


def choice(row, tv):
    rate = ceiling(row["pilot_plus"], tv)
    require(abs(rate - row["ceiling"]) < 1e-9, "incorrect pilot ceiling")
    require(row["local"] == (202237 if tv else 129432), "wrong local reserve after pilot")
    if rate < 0.01:
        require(
            row["status"] == "below_target"
            and row["rate"] is None
            and row["joint"] is None
            and not row["selected"]
            and not row["test"],
            "premature target stop",
        )
        return "skip", 0
    r = row["rate"]
    n = row["joint"]
    require(abs(r - rate) < 1e-9 and type(n) is int, "wrong measured disagreement")
    power = check_power(n, r, tv)
    require(0.9125 - 1e-8 <= power < 0.925, "paired power or bill inconsistent with the pilot")
    if 1.5 * n + 24 < row["local"] + 48:
        return "joint", n
    return "local", row["local"]


def bill(row, name, tv):
    n, calls, cal, gates = (row[k] for k in ("measurements", "calls", "calibration", "entanglers"))
    require(
        all(type(x) is int and x >= 0 for x in (n, calls, cal, gates))
        and type(row["selected"]) is bool
        and type(row["test"]) is bool,
        "invalid bill or decision type",
    )
    if name == "sequential":
        require(
            row["instrument"] == "local"
            and gates == 0
            and 1 <= n // 1024 <= 976
            and n % 1024 == 0
            and calls == 2 * (n // 1024)
            and cal == 32
            and row["status"] in ("approve", "hold", "unresolved")
            and (row["status"] != "unresolved" or n == 976 * 1024)
            and (row["status"] == "approve") == row["test"] == row["selected"],
            "sequential bill",
        )
    else:
        has_pilot = name == "choice"
        actor, training = choice(row, tv) if has_pilot else ("local", 193920 if tv else 124109)
        jobs = int(has_pilot) + {"skip": 0, "local": 2, "joint": 1}[actor]
        require(
            row["instrument"] == actor
            and cal == 16 * jobs
            and calls == jobs
            and n == 2048 * has_pilot + training
            and gates == (training if actor == "joint" else 0),
            "fixed measurement or calibration bill",
        )
        if actor != "skip":
            require(
                row["status"] in ("better", "worse", "unresolved", "conflict", "unchecked")
                and (row["status"] == "better") == row["selected"],
                "fixed deployment",
            )
    total = n + cal + 4096 + 2 * 16
    return dict(total=total, calls=calls + 2, price=total + 8 * (calls + 2) + 0.5 * gates)


def summaries(data):
    require(
        data["format"] == "blackout.matched-study/1"
        and data["pilot"] == 2048
        and data["calibration_per_setting"] == 16
        and data["audit"] == 4096
        and data["entangler"] == 0.5
        and data["overhead"] == 8
        and len(data["records"]) == 272,
        "cohort",
    )
    groups = {key: {m: [] for m in METHODS} for key in (*GROUPS, "all")}
    for i, trial in enumerate(data["records"]):
        g = i // 64
        actual = GROUPS[g]
        tv = 0.0005 if g == 2 else 0.0
        target = 0.01 if g < 4 and i % 64 < 32 else 0.0
        require(
            trial["seed"] == 834200 + i
            and trial["group"] == actual
            and trial["gain"] == target
            and trial["tv"] == tv
            and trial["rate"] == (0.01, 0.05, 0.05, 1.0, 0.0)[g]
            and abs(trial["audit"]) <= 1
            and trial["audit"] * 2048 == round(trial["audit"] * 2048)
            and set(trial["methods"]) == set(METHODS),
            "trial group or audit",
        )
        for name, row in trial["methods"].items():
            info = bill(row, name, tv)
            selected = row["selected"]
            point = dict(
                **info,
                instrument=row["instrument"],
                approved=bool(target and selected),
                false=bool(not target and selected),
                test=row["test"],
                mismatch=selected != row["test"],
                gain=selected * target,
                observed=selected * trial["audit"],
            )
            groups[actual][name].append(point)
            groups["all"][name].append(point)

    def summary(rows):
        return dict(
            count=len(rows),
            instruments=dict(Counter(r["instrument"] for r in rows)),
            **{k: sum(r[k] for r in rows) for k in ("approved", "false", "test", "mismatch")},
            **{k: fmean(r[k] for r in rows) for k in ("total", "calls", "price", "gain", "observed")},
        )

    return {g: {m: summary(rows) for m, rows in group.items()} for g, group in groups.items()}


def paired_audit(data):
    """Noise of the common audit, conditional on the realized deployments.

    Only policy disagreements can change the audited difference. Charge
    both baselines in the same 95 percent error budget. This says nothing
    about the distribution of future training outcomes.
    """
    comparisons = {}
    records = data["records"]
    for rival in ("fixed", "sequential"):
        masks = [
            int(row["methods"]["choice"]["selected"]) - int(row["methods"][rival]["selected"])
            for row in records
        ]
        disagree = sum(map(abs, masks))
        observation = fmean(diff * row["audit"] for diff, row in zip(masks, records, strict=True))
        truth = fmean(diff * row["gain"] for diff, row in zip(masks, records, strict=True))
        error = math.sqrt(2 * math.log(80) * disagree / data["audit"]) / len(records)
        comparisons[rival] = dict(
            disagreements=disagree,
            observed=observation,
            model=truth,
            conditional_interval=[observation - error, observation + error],
        )
    return comparisons


def replay(data):
    require(
        data["format"] == "blackout.paired-replay/1" and len(data["cases"]) == 5,
        "calibration scenarios",
    )
    for row, tv in zip(data["cases"], (0.0, 0.0005, 0.001, 0.002, 0.0025), strict=True):
        require(
            row["source"] == "ibm_phoenix-dbl92nl8mdtc73d5mqmg"
            and row["tv"] == tv
            and row["external_attempts"] == 36864
            and row["calibration_added"] == 0,
            "different source",
        )
        local, joint = row["local"], row["joint"]
        require(
            row["prices"]
            == dict(joint=1.5 * joint + 24 if joint else None, local=local + 48 if local else None),
            "projected bill",
        )
        if tv == 0.0025:
            require(
                row["status"] == "unpriced"
                and row["selected"] is local is joint is row["rate"] is None,
                "noise exceeds sensitivity",
            )
        else:
            require(
                row["status"] == "priced"
                and row["selected"] == "joint"
                and (local is None or 1.5 * joint + 24 < local + 48)
                and abs(row["rate"] - 0.01708021389109038 - tv) < 1e-10
                and check_power(joint, row["rate"], tv) > 0.9125,
                "replay projection",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    results = ROOT / "results"
    data = json.loads((results / "matched.json").read_text(encoding="utf8"))
    bracket = bracket_table(data["brackets"])
    groups = summaries(data)
    replay(json.loads((results / "paired-replay.json").read_text(encoding="utf8")))
    if args.json:
        print(
            json.dumps(
                dict(brackets=bracket, groups=groups, paired=paired_audit(data)),
                indent=2,
                allow_nan=False,
            )
        )
    else:
        print("Checked ten paired certificates, five replay scenarios and 272 simulated trials.")
        for name, row in groups["all"].items():
            print(f"{name:12} {row['total']:10.1f} calibrated attempts with audit")


if __name__ == "__main__":
    main()
