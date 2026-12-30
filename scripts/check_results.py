#!/usr/bin/env python3
"""Reconcile the checked-in tables without importing NumPy or Blackout.

Run this after scripts/check_replay.py. This checks arithmetic on the
published derived rows. The benchmark programs regenerate the rows.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"


def load(name):
    obj = json.loads((ROOT / (name + ".json")).read_text(encoding="utf8"))
    need(
        obj[
            "fresh_physical_queries"
            if name in ("transfer", "anisotropic")
            else "fresh_hardware_queries"
        ]
        == 0,
        "hardware provenance",
    )
    return obj


def need(value, why):
    if not value:
        raise ValueError(why)


def same(a, b):
    need(
        math.isfinite(a) and math.isclose(a, b, rel_tol=1.0e-10, abs_tol=2.0e-11),
        f"reported {a}, expected {b}",
    )


def mean(xs):
    return statistics.fmean(xs)


def simulation(name):
    doc = load(name)
    seeds = list(range(doc["seed_start"], doc["seed_start"] + doc["trials"]))
    need(len(seeds) == 48 and seeds[0] == (340119 if name == "transfer" else 601333), "campaign")
    limits = [64, 256, 1024, 4096, 16384]
    need(
        doc["tasks"] == 11 and doc["weights"] == list(range(5, 16)) and doc["shots_per_axis"] == limits,
        "protocol",
    )
    need(doc["calibration_per_setting"] == 16 and doc["audit_shots"] == 16448, "cost assumptions")
    methods = {
        "classical",
        "plugin",
        "frames",
        "frames_fresh",
        "reuse",
        "fresh",
        "svd",
        "svd_fresh",
        "portfolio",
        "portfolio_fresh",
    }
    rows = {}
    with (ROOT / (name + ".csv")).open() as stream:
        for row in csv.DictReader(stream):
            key = int(row["seed"]), int(row["per_axis"]), row["method"]
            need(key not in rows, "duplicate trial")
            rows[key] = row
    need(
        set(rows) == {(seed, n, arm) for seed in seeds for n in limits for arm in methods},
        "incomplete trial ledger",
    )
    first = {arm: None for arm in methods}
    for j, (group, n) in enumerate(zip(doc["results"], limits, strict=True), 1):
        need(group["per_basis"] == n and set(group["means"]) == methods, "budget")
        truth = [float(rows[k, n, "classical"]["oracle"]) for k in seeds]
        same(group["oracle"], mean(truth))
        for arm, values in group["means"].items():
            hist = [rows[k, n, arm] for k in seeds]
            count = 0 if arm == "classical" else 11 if arm == "fresh" or arm.endswith("_fresh") else 1
            shots = 4 * count * (n + j * 16)
            for row, t in zip(hist, truth, strict=True):
                same(float(row["oracle"]), t)
                need(
                    0 <= float(row["actual"]) <= t + 1.0e-10
                    and 0 <= int(row["harmful"]) <= int(row["approvals"]) <= 11
                    and 0 <= int(row["lost"]) <= shots,
                    "invalid experiment",
                )
            regret = [t - float(row["actual"]) for t, row in zip(truth, hist, strict=True)]
            rate = mean(g <= 0.01 for g in regret)
            for field, key in [
                ("exact", "actual"),
                ("held", "held"),
                ("below_classical", "harmful"),
                ("approvals", "approvals"),
                ("lost", "lost"),
                ("frame_interval_miss", "misses"),
            ]:
                same(values[field], mean(float(row[key]) for row in hist))
            same(values["regret"], mean(regret))
            same(values["queries"], 4 * j * count)
            same(values["calibration"], 4 * 16 * j * count)
            same(values["total"], shots)
            same(values["with_audit"], shots + 16448)
            same(values["share_within_one_point"], rate)
            ok = mean(regret) <= 0.005 and rate >= 0.9
            need(values["target"] == ok, "target")
            if ok and first[arm] is None:
                first[arm] = values
        for arm, control, estimate, se in [
            ("reuse", "fresh", group["held_difference"], group["paired_trial_se"]),
            ("frames", "frames_fresh", group["frame_difference"], group["frame_paired_se"]),
            *[
                (a, a + "_fresh", group["paired"][a]["mean"], group["paired"][a]["se"])
                for a in ("svd", "portfolio")
            ],
        ]:
            delta = [float(rows[k, n, arm]["held"]) - float(rows[k, n, control]["held"]) for k in seeds]
            same(estimate, mean(delta))
            same(se, statistics.stdev(delta) / math.sqrt(len(seeds)))
    need(doc["first_passing"] == first, "first observed target crossing")
    observed = []
    for arm in ("portfolio", "portfolio_fresh"):
        chosen = next(group["per_basis"] for group in doc["results"] if group["means"][arm]["target"])
        observed.append([float(rows[k, chosen, arm]["held"]) for k in seeds])
    delta = [a - b for a, b in zip(*observed, strict=True)]
    print(
        name,
        "first-crossing paired percentage points",
        round(100 * mean(delta), 4),
        "SE",
        round(100 * statistics.stdev(delta) / math.sqrt(len(seeds)), 4),
    )
    return len(rows)


def dynamics():
    doc = load("dynamics")
    for name, value in doc["mean_rmse"].items():
        same(value, mean(r[name] for r in doc["campaigns"]))
    for r in doc["scaling"]:
        need(
            r["parameters"] == 2 * r["wires"] - 1
            and r["outputs"] == 7 * r["wires"] - 4
            and r["factor_slots"] <= 4 * r["edges"]
            and r["sampled_shots"] == 0
            and r["max_four_coordinate_error"] <= 2.0e-8,
            "scaling result",
        )
    for name, start, n, shots in [
        ("refinement", 705131, 24, 8192),
        ("full-strings", 320009, 10, 8192),
        ("readout", 919871, 12, 4096),
    ]:
        report = load(name)
        trials = report["trials"]
        need(
            [r["seed"] for r in trials] == [start + 1009 * i for i in range(n)], "simulation seed list"
        )
        summary = report["summary"]
        for method, avg in summary["means"].items():
            values = [row["methods"][method] for row in trials]
            for v in values:
                need(
                    v["training_shots"] + v["calibration"] + v["validation_shots"] == shots
                    and v["additional_training_queries"] == 0,
                    "outcome accounting",
                )
                if "independent_local_gain" in v:
                    g = v["independent_local_gain"]
                    r = g["sampling"] + g["systematic"] + g["approximation"]
                    same(g["upper"], g["estimate"] + r)
                    same(g["lower"], g["estimate"] - r)
            for k, value in avg.items():
                same(
                    value, sum(r[k] for r in values) if k == "converged" else mean(v[k] for v in values)
                )
        paired = [
            r["methods"]["refine"]["unseen_input_rmse"] - r["methods"]["single"]["unseen_input_rmse"]
            for r in trials
        ]
        same(summary["paired_mean"], mean(paired))
        same(summary["paired_se"], statistics.stdev(paired) / math.sqrt(n))
        same(summary["improved"], sum(z < 0 for z in paired))
        if name == "refinement":
            incremental = [
                r["methods"]["refine"]["unseen_input_rmse"]
                - r["methods"]["weighted"]["unseen_input_rmse"]
                for r in trials
            ]
            print(
                "incremental refinement",
                sum(v < 0 for v in incremental),
                "of",
                len(trials),
                "paired",
                round(mean(incremental), 6),
                "SE",
                round(statistics.stdev(incremental) / math.sqrt(n), 6),
            )


def joint():
    doc = load("joint")
    for r in doc["cases"]:
        s = r["sensitivity"]
        c = r["calibration_shots"]
        lower = -1.0 if not c else max(-1.0, 2 * r["plus"] / c - 1.0 - math.sqrt(2 * math.log(100) / c))
        same(lower, r["lower_yy"])
        cost = 4.0 if r["mode"] == "product" else 2 * (1.0 - s * lower) / s**2
        n = math.ceil(cost / doc["target_variance"])
        need(r["measurement_shots"] == n and r["total"] == n + c, "joint design")
        same(r["upper_variance"], cost / n)
        same(r["predecessor_lower"], cost / (n - 1))


def stopping():
    doc = load("stopping")
    rows = [json.loads(line) for line in (ROOT / "stopping.jsonl").read_text().splitlines()]
    need([r["seed"] for r in rows] == list(range(802011, 802107)), "stopping seeds")
    limits = [64, 256, 1024, 4096]
    need(doc["limits"] == limits, "stopping levels")
    held = {}
    for arm in ("reuse", "retrain"):
        scores = []
        latent = []
        regrets = []
        counts = dict(cap=0, classical=0, adopt=0)
        failures = 0
        for i, row in enumerate(rows):
            run = row[arm]
            need(row["unequal"] == bool(i % 2) and row["audit"]["total"] == 16640, "audit contract")
            trials = run["decisions"]
            need(len(trials) == 11, "missing task")
            for trial in trials:
                counts[trial["status"]] += 1
                failures += int(trial["harmful"])
                need(
                    0 < trial["level"] <= 4 and (trial["status"] != "cap" or trial["level"] == 4),
                    "bad stopping rule",
                )
            steps = [u["level"] for u in trials]
            if arm == "reuse":
                steps = [max(steps)]
            paid = 4 * sum(limits[level - 1] for level in steps)
            fee = 64 * sum(steps)
            need(
                run["measurements"] == paid
                and run["calibration"] == fee
                and run["queries"] == fee // 16
                and run["total"] == paid + fee
                and run["audited"] == paid + fee + 16640
                and 0 <= run["lost"] <= paid,
                "cost",
            )
            scores.append(mean(x["held"] for x in trials))
            latent.append(mean(x["actual"] for x in trials))
            regrets.append(row["oracle"] - latent[-1])
        summary = doc[arm]
        for k, v in summary["average"].items():
            same(v, mean(r[arm][k] for r in rows))
        rate = mean(err <= 0.01 for err in regrets)
        same(summary["within_target"], rate)
        same(summary["held"], mean(scores))
        same(summary["actual"], mean(latent))
        same(summary["mean_regret"], mean(regrets))
        need(
            summary["harmful"] == failures
            and summary["stops"] == counts
            and summary["passed"] == (rate >= 0.9 and mean(regrets) <= 0.005),
            "stopping summary",
        )
        held[arm] = scores
    delta = [a - b for a, b in zip(held["reuse"], held["retrain"], strict=True)]
    same(doc["paired"]["mean"], mean(delta))
    same(doc["paired"]["se"], statistics.stdev(delta) / math.sqrt(len(delta)))
    print("Reconciled 96 early-stopping campaigns with noisy audits.")


def decoder():
    d = load("decoder")
    archive = json.loads((ROOT.parent / "src/blackout/fixtures/ibm.json").read_text())
    need(len(d["results"]) == 4, "decoder cases")
    for row in d["results"]:
        records = archive["series"][row["device"] + "_blocked_static"]
        expected = records["equal_by_repeat_and_setting"]
        n = archive["shots_per_setting_repeat"]
        need(row["train_shots"] == row["audit_shots"] == n * len(expected) * 4, "decoder costs")
        z0, x0, z1, x1 = [2 * sum(q[j] for q in expected) / (len(expected) * n) - 1 for j in range(4)]
        for b, test in zip([0.0, math.pi / 4], row["comparisons"], strict=True):
            angle = row["angles"][0]
            c = (math.cos(b) - math.cos(angle)) / 4
            s = (math.sin(b) - math.sin(angle)) / 4
            change = test["gain"]
            coef = dict(zip(change["words"], change["coefficients"][0], strict=True))
            for word, value in {
                "I": 0.0,
                "X0 X1": c,
                "X0 Z1": s,
                "Z0 X1": -s,
                "Z0 Z1": c,
                "Y0 Y1": 0.0,
            }.items():
                same(coef[word], value)
            gain = c * (z0 - x1) + s * (z1 + x0)
            need(test["lower"] <= gain <= test["upper"], "decoder estimate")
            need((test["status"] == "better") == (test["lower"] > 0), "decoder status")
    print("Confirmed YY cancellation, joint signs, accounting and direct decoder gains.")


if __name__ == "__main__":
    stopping()
    decoder()
    dynamics()
    joint()
    checks = sum(simulation(n) for n in ("transfer", "anisotropic"))
    print(
        f"Reconciled {checks:,} method/budget rows, 46 circuit trials, scaling and calibration tables."
    )
