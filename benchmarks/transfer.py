"""A reproducible, paired campaign on independently simulated rotated sources.

Compare evidence reuse and discarding the same source history when tasks change.
Every method is allowed the correct structural prior for its proposed policy.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np

from blackout import Archive, Block, Policy, Setting, Task
from blackout.frames import FrameFamily, Portfolio

METHODS = (
    "reuse",
    "fresh",
    "frames",
    "frames_fresh",
    "svd",
    "svd_fresh",
    "portfolio",
    "portfolio_fresh",
    "plugin",
    "classical",
)
WEIGHTS = tuple(range(5, 16))
PREFIX = (64, 256, 1024, 4096, 16384)
CALIBRATION = 16
AUDIT = 4096


def propose(tensor, p):
    # Projection onto a rotated isotropic correlation matrix, a strong prior
    # which is correct for every source in this controlled experiment.
    c = tensor[0, 0] + tensor[1, 1]
    s = tensor[1, 0] - tensor[0, 1]
    return Policy.rotations(
        [0.0, math.pi / 2], [math.atan2(-p * s + q * c, p * c + q * s) for q in (10, -10)]
    )


def draw(t, sid, index, seed, *, audit=False):
    """Prefix schedules in one stream. Budget counts unsuccessful attempts."""
    rng = np.random.default_rng(seed)
    alpha = 0.05 if index == 0 else 0.05 / len(WEIGHTS)
    log = Archive(f"source-{sid}", "simulation", alpha=alpha)
    last = 0
    for k, upto in enumerate((AUDIT,) if audit else PREFIX):
        blocks = []
        n = upto - last
        v = 1.0 if audit else 0.96
        b = 0.0 if audit else 0.004
        for j, mean in enumerate(t.ravel()):
            i, h = divmod(j, 2)
            cmd = Setting(n, math.pi * i / 2, math.pi * h / 2)
            drift = 0 if audit else rng.uniform(-b, b)
            lost = 0 if audit else int(rng.binomial(n, 0.002))
            plus = int(rng.binomial(n - lost, (1 + v * mean + drift) / 2))
            blocks.append(
                Block(
                    log.source,
                    f"{index}-{k}-{j}",
                    cmd,
                    (plus, n - lost - plus),
                    lost=lost,
                    bias_bound=b,
                    sensitivity=v,
                    calibration_shots=CALIBRATION,
                )
            )
        log = log.add(*blocks)
        last = upto
        yield log


def outcome(task, plan, log, state):
    d = task.compile(plan, log)
    return d.offset + float(np.dot(d.coef, state.ravel()))


def average(x):
    return statistics.fmean(map(float, x))


def trial(seed, *, anisotropic=False):
    data = []
    streams = np.random.SeedSequence(seed).spawn(len(WEIGHTS) + 2)
    rng = np.random.default_rng(streams[0])
    phi = rng.uniform(-math.pi, math.pi)
    strength = rng.uniform(0.55, 0.985)
    a, b = strength * math.cos(phi), strength * math.sin(phi)
    t = np.array([[a, -b], [b, a]])
    ratio = 1.0
    if anisotropic:
        ratio = float(rng.uniform(0.55, 0.98))
        tilt = rng.uniform(-math.pi, math.pi)
        x, y = math.cos(tilt), math.sin(tilt)
        t = t @ np.diag([1.0, ratio]) @ np.array([[x, -y], [y, x]])
    # Equal observation law in every arm. The training stream for the first
    # task is identical to the one that the reuse arm retains.
    histories = [list(draw(t, seed, i + 1, streams[i + 1])) for i in range(len(WEIGHTS))]
    audit = next(draw(t, seed, -1, streams[-1], audit=True))
    held = audit.tensor()
    for step, limit in enumerate(PREFIX):
        from dataclasses import replace

        kept = replace(histories[0][step], alpha=0.05)
        row = {}
        for method in METHODS:
            start = time.process_time()
            frame = FrameFamily(kept, looks=len(PREFIX)) if method == "frames" else None
            if method == "portfolio":
                frame = Portfolio(kept, looks=len(PREFIX))
            fresh = method == "fresh" or method.endswith("_fresh")
            scores = []
            estimates = []
            misses = missed_interval = 0
            approvals = 0
            oracle = []
            for i, p in enumerate(WEIGHTS):
                task = Task(((p, p), (10, -10)))
                classical, ref = task.classical()
                optimum = max(
                    float(classical),
                    0.5 + strength * math.hypot(max(p, 10), min(p, 10) * ratio) / (2 * (p + 10)),
                )
                oracle.append(optimum)
                log = histories[i][step] if fresh else kept
                if method == "frames_fresh":
                    frame = FrameFamily(log, looks=len(PREFIX))
                if method == "portfolio_fresh":
                    frame = Portfolio(log, looks=len(PREFIX))
                chosen = ref
                if frame is not None:
                    output = frame.learn(task)
                    approvals += int(output.accepted)
                    true = average(outcome(task, p, log, t) for p in output.branches)
                    estimate = average(outcome(task, p, log, held) for p in output.branches)
                    if true < output.lower - 1.0e-9 or true > output.upper + 1.0e-9:
                        missed_interval += 1
                elif method != "classical":
                    cand = task.fit(log) if method.startswith("svd") else propose(log.tensor(), p)
                    if method == "plugin":
                        take = outcome(task, cand, log, log.tensor()) > float(classical)
                    else:
                        take = task.compare(log, cand).verdict == "better"
                    if take:
                        chosen = cand
                        approvals += 1
                if frame is None:
                    true = outcome(task, chosen, log, t)
                    estimate = outcome(task, chosen, log, held)
                misses += int(true < float(classical) - 1.0e-10)
                scores.append(true)
                estimates.append(estimate)
                if true > optimum + 1.0e-10:
                    raise ArithmeticError("Inconsistent analytical benchmark")
            scale = len(WEIGHTS) if fresh else (0 if method == "classical" else 1)
            paid = kept.costs["total"] * scale
            lost = (
                sum(v[step].costs["lost"] for v in histories) if fresh else kept.costs["lost"] * scale
            )
            row[method] = dict(
                exact=average(scores),
                held=average(estimates),
                regret=average(oracle) - average(scores),
                approvals=approvals,
                below_classical=misses,
                frame_interval_miss=missed_interval,
                total=paid,
                with_audit=paid + audit.costs["total"],
                calibration=kept.costs["calibration"] * scale,
                queries=kept.costs["blocks"] * scale,
                lost=lost,
                cpu=time.process_time() - start,
            )
        data.append(dict(per_basis=limit, methods=row, oracle=average(oracle)))
    return data


def aggregate(rows):
    results = []
    for j, p in enumerate(PREFIX):
        group = [r[j] for r in rows]
        cases = {}
        for method in METHODS:
            values = [t["methods"][method] for t in group]
            keys = (
                "exact",
                "held",
                "regret",
                "total",
                "with_audit",
                "calibration",
                "queries",
                "lost",
                "approvals",
                "below_classical",
                "frame_interval_miss",
                "cpu",
            )
            summary = {k: average(r[k] for r in values) for k in keys}
            summary["share_within_one_point"] = average(r["regret"] <= 0.01 for r in values)
            summary["target"] = summary["regret"] <= 0.005 and summary["share_within_one_point"] >= 0.90
            cases[method] = summary
        diff = [g["methods"]["reuse"]["held"] - g["methods"]["fresh"]["held"] for g in group]
        frame_diff = [
            g["methods"]["frames"]["held"] - g["methods"]["frames_fresh"]["held"] for g in group
        ]
        paired = {}
        for label in ("svd", "portfolio"):
            delta = [
                g["methods"][label]["held"] - g["methods"][label + "_fresh"]["held"] for g in group
            ]
            paired[label] = dict(
                mean=average(delta), se=statistics.stdev(delta) / math.sqrt(len(delta))
            )
        results.append(
            dict(
                paired=paired,
                frame_difference=average(frame_diff),
                frame_paired_se=statistics.stdev(frame_diff) / math.sqrt(len(diff)),
                per_basis=p,
                means=cases,
                oracle=average(g["oracle"] for g in group),
                held_difference=average(diff),
                paired_trial_se=statistics.stdev(diff) / math.sqrt(len(diff)),
            )
        )
    return results


def run(count, start=340119, *, anisotropic=False):
    if count < 2:
        raise ValueError("Use at least two independent trials")
    start_time = time.perf_counter()
    rows = [trial(j, anisotropic=anisotropic) for j in range(start, start + count)]
    results = aggregate(rows)
    # Include all rows, not only the first passing point, and make the
    # aggregate reproducible by summing independently scored source trials.
    observations = []
    for i, row in enumerate(rows):
        observations.append(
            dict(
                seed=start + i,
                points=[
                    {
                        key: [
                            v["exact"],
                            v["held"],
                            v["below_classical"],
                            v["approvals"],
                            v["lost"],
                            v["frame_interval_miss"],
                        ]
                        for key, v in condition["methods"].items()
                    }
                    for condition in row
                ],
                optimum=row[0]["oracle"],
            )
        )
    first = {
        key: next((g["means"][key] for g in results if g["means"][key]["target"]), None)
        for key in results[0]["means"]
    }
    return dict(
        kind="independent CPU simulations",
        trials=count,
        # Small CSV-equivalent trial summary gets written separately.
        observations=observations,
        unequal_axes=anisotropic,
        seed_start=start,
        tasks=len(WEIGHTS),
        weights=WEIGHTS,
        shots_per_axis=PREFIX,
        calibration_per_setting=CALIBRATION,
        audit_shots=4 * (AUDIT + CALIBRATION),
        fresh_physical_queries=0,
        max_mean_regret=0.005,
        min_fraction_within_one_point=0.90,
        first_passing=first,
        results=results,
        wall_seconds=time.perf_counter() - start_time,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=int, default=48)
    p.add_argument("--out", type=Path)
    p.add_argument("--rows", type=Path)
    p.add_argument("--seed", type=int, default=340119)
    p.add_argument("--unequal", action="store_true")
    args = p.parse_args()
    data = run(args.trials, start=args.seed, anisotropic=args.unequal)
    observations = data.pop("observations")
    if args.rows:
        import csv

        with args.rows.open("x", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(
                [
                    "seed",
                    "oracle",
                    "per_axis",
                    "method",
                    "actual",
                    "held",
                    "harmful",
                    "approvals",
                    "lost",
                    "misses",
                ]
            )
            for record in observations:
                for budget, methods in zip(PREFIX, record["points"], strict=True):
                    for key, v in methods.items():
                        w.writerow([record["seed"], record["optimum"], budget, key, *v])
    if args.out:
        with args.out.open("x") as f:
            json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
    for row in data["results"]:
        print(
            row["per_basis"],
            [(key, round(v["regret"], 5), v["target"]) for key, v in row["means"].items()],
        )
    print("elapsed", data["wall_seconds"])
