"""Frozen policy comparison with noisy validation and per-task early stopping."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from blackout import Portfolio, Task

if __package__:
    from .transfer import PREFIX, WEIGHTS, draw, outcome
else:
    from transfer import PREFIX, WEIGHTS, draw, outcome

LOOKS = 4


def trial(seed, unequal):
    seeds = np.random.SeedSequence(seed).spawn(13)
    rng = np.random.default_rng(seeds[0])
    angle = rng.uniform(-math.pi, math.pi)
    strength = rng.uniform(0.55, 0.985)
    a, b = math.cos(angle), math.sin(angle)
    ratio = float(rng.uniform(0.55, 0.98)) if unequal else 1.0
    phi = rng.uniform(-math.pi, math.pi)
    c, s = math.cos(phi), math.sin(phi)
    tensor = (
        strength * np.array([[a, -b], [b, a]]) @ np.diag([1.0, ratio]) @ np.array([[c, -s], [s, c]])
    )
    tasks = [Task([[p, p], [10, -10]]) for p in WEIGHTS]
    oracle = statistics.mean(
        max(
            float(task.classical()[0]),
            0.5 + strength * math.hypot(max(p, 10), min(p, 10) * ratio) / (2 * (p + 10)),
        )
        for task, p in zip(tasks, WEIGHTS, strict=True)
    )
    # One independent audit is reused for both frozen outputs per task.
    from itertools import islice

    audit = next(islice(draw(tensor, seed, -1, seeds[-1]), LOOKS - 1, LOOKS))
    measured = audit.tensor()
    row = dict(seed=seed, unequal=unequal, oracle=oracle, audit=audit.costs)

    def solve(shared):
        start = time.process_time()
        actions = {}
        attempts = calibration = lost = queries = 0
        entries = range(1 if shared else len(tasks))
        for trial_idx in entries:
            pending = set(range(len(tasks))) if shared else {trial_idx}
            for level, source in enumerate(
                islice(draw(tensor, seed, trial_idx + 1, seeds[trial_idx + 1]), LOOKS), 1
            ):
                if shared:
                    source = replace(source, alpha=0.05)
                selector = Portfolio(source, looks=LOOKS)
                sigma = np.linalg.svd(source.tensor(), compute_uv=False)
                radius = selector.archive.ellipsoid()
                for k in sorted(pending):
                    task = tasks[k]
                    p = WEIGHTS[k]
                    choice = selector.learn(task)
                    upper = 0.5 + math.hypot(
                        max(p, 10) * (sigma[0] + radius), min(p, 10) * (sigma[1] + radius)
                    ) / (2 * (p + 10))
                    if choice.accepted or level == LOOKS or upper <= choice.classical:
                        actions[k] = (
                            choice,
                            level,
                            "adopt"
                            if choice.accepted
                            else ("classical" if upper <= choice.classical else "cap"),
                        )
                        pending.remove(k)
                if not pending:
                    attempts += source.costs["measurements"]
                    calibration += source.costs["calibration"]
                    lost += source.costs["lost"]
                    queries += source.costs["blocks"]
                    break
        cpu = time.process_time() - start
        decisions = []
        for k, task in enumerate(tasks):
            option, level, status = actions[k]
            latent = statistics.fmean(outcome(task, p, audit, tensor) for p in option.branches)
            noisy = statistics.fmean(outcome(task, p, audit, measured) for p in option.branches)
            decisions.append(
                dict(
                    actual=latent,
                    held=noisy,
                    status=status,
                    level=level,
                    harmful=bool(latent < option.classical - 1.0e-10),
                )
            )
        return dict(
            decisions=decisions,
            cpu=cpu,
            calibration=calibration,
            measurements=attempts,
            lost=lost,
            queries=queries,
            total=attempts + calibration,
            audited=attempts + calibration + audit.costs["total"],
        )

    row.update(reuse=solve(True), retrain=solve(False))
    return row


def summarize(rows):
    summary = {}
    held = {}
    for method in ("reuse", "retrain"):
        sub = [r[method] for r in rows]
        points = [statistics.fmean(d["actual"] for d in u["decisions"]) for u in sub]
        held[method] = [statistics.fmean(d["held"] for d in u["decisions"]) for u in sub]
        regret = [r["oracle"] - v for r, v in zip(rows, points, strict=True)]
        rate = statistics.fmean(err <= 0.01 for err in regret)
        summary[method] = dict(
            average={
                k: statistics.fmean(v[k] for v in sub)
                for k in ("measurements", "calibration", "total", "audited", "lost", "queries", "cpu")
            },
            harmful=sum(d["harmful"] for v in sub for d in v["decisions"]),
            actual=statistics.fmean(points),
            held=statistics.fmean(held[method]),
            mean_regret=statistics.fmean(regret),
            within_target=rate,
            passed=statistics.fmean(regret) <= 0.005 and rate >= 0.90,
            stops={
                status: sum(d["status"] == status for v in sub for d in v["decisions"])
                for status in ("adopt", "classical", "cap")
            },
        )
    delta = [x - y for x, y in zip(held["reuse"], held["retrain"], strict=True)]
    summary["paired"] = dict(
        mean=statistics.fmean(delta), se=statistics.stdev(delta) / math.sqrt(len(delta))
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--count", type=int, default=96)
    args = p.parse_args()
    start = time.perf_counter()
    rows = [trial(802011 + i, bool(i % 2)) for i in range(args.count)]
    data = dict(
        kind="CPU simulation with noisy audit",
        fresh_hardware_queries=0,
        limits=PREFIX[:LOOKS],
        wall_seconds=time.perf_counter() - start,
        summary=summarize(rows),
        rows=rows,
    )
    print(json.dumps(data["summary"], indent=2))
    if args.out:
        rows = data.pop("rows")
        summary = data.pop("summary")
        with args.out.open("x") as f:
            json.dump({**data, **summary}, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\\n")
        with args.out.with_suffix(".jsonl").open("x") as f:
            for entry in rows:
                f.write(
                    json.dumps(entry, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\\n"
                )
