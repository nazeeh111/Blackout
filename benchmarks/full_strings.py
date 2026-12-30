"""Paired comparison of local summaries and full outcome likelihood.

Run from the project root after installation. Report all trials, including
failed line searches and inexact fits. These simulated chains fall within
the structural assumptions of every circuit model in the comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from blackout import IsingKernel
from blackout.dynamics import learn, local_prediction, local_words, product_inputs
from blackout.shadows import compare
from blackout.sources import simulate_chain


def experiment(seed, *, shots=4096, readout=0.0, steps=60, full=True):
    n = 16
    probes = product_inputs(n, seed=seed)
    theta = np.random.default_rng(seed + 1).uniform(-0.6, 0.6, 2 * n - 1)
    test = product_inputs(n, 20, seed=seed + 31)
    truth = local_prediction(test, theta)
    logs = [
        simulate_chain(x, theta, shots, seed=seed + i + 2, source=f"source-{i}", readout=readout)
        for i, x in enumerate(probes)
    ]
    train, audit = zip(*(s.split(s.n * 4 // 5) for s in logs), strict=True)
    data = {}
    k = IsingKernel(n)
    local = local_words(n)
    # Pair a fully frozen outcome-only evaluation with an independent
    # input evaluation against the known simulator, untouched by training.
    held_target = np.stack([s.moments(local) for s in audit])
    regression = k.match(probes, train, words=local)
    candidates = [
        ("single", dict(observables=local, initial=np.zeros(2 * n - 1), engine="factor")),
        ("unweighted", dict(engine="factor")),
        ("weighted", dict(engine="weighted")),
        ("refine", dict(engine="refine", likelihood_options=dict(readout=readout))),
    ]
    if full:
        candidates.append(
            ("likelihood", dict(engine="likelihood", likelihood_options=dict(readout=readout)))
        )
    for name, kwargs in candidates:
        t0 = time.perf_counter()
        c0 = time.process_time()
        model = learn(probes, train, steps=steps, **kwargs)
        cpu = time.process_time() - c0
        elapsed = time.perf_counter() - t0
        params = model.fit.angles
        error = local_prediction(test, params) - truth
        observed = k.predict(params, probes, words=local) * (1 - 2 * readout)
        info = dict(
            unseen_input_rmse=float(np.sqrt(np.mean(error**2))),
            seen_probe_audit_rmse=float(np.sqrt(np.mean((observed - held_target) ** 2))),
            training_shots=model.accounting["total"],
            calibration=model.accounting["calibration"],
            validation_shots=sum(log.cost for log in audit),
            additional_training_queries=0,
            evaluations=model.accounting.get("evaluations", model.fit.evaluations),
            rejected=model.accounting.get("failed_steps", model.fit.rejected),
            converged=model.fit.converged,
            cpu_seconds=cpu,
            wall_seconds=elapsed,
        )
        if not readout:
            decision = compare(
                regression.change(np.zeros(2 * n - 1), params),
                audit,
                method="frozen",
                family=len(candidates),
            )
            info["independent_local_gain"] = decision.dump()
        data[name] = info
    return dict(seed=seed, readout=readout, methods=data)


def summary(rows):
    result = {}
    for name in rows[0]["methods"]:
        records = [trial["methods"][name] for trial in rows]
        result[name] = {
            key: statistics.fmean(v[key] for v in records)
            for key in (
                "unseen_input_rmse",
                "seen_probe_audit_rmse",
                "cpu_seconds",
                "wall_seconds",
                "evaluations",
                "rejected",
            )
        }
        result[name]["converged"] = sum(q["converged"] for q in records)
    differences = [
        x["methods"]["refine"]["unseen_input_rmse"] - x["methods"]["single"]["unseen_input_rmse"]
        for x in rows
    ]
    return dict(
        means=result,
        paired_mean=statistics.fmean(differences),
        paired_se=statistics.stdev(differences) / math.sqrt(len(rows)),
        improved=sum(d < 0.0 for d in differences),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--seed", type=int, default=320009)
    p.add_argument("--shots", type=int, default=4096)
    p.add_argument("--readout", type=float, default=0.0)
    p.add_argument("--out", type=Path)
    p.add_argument("--skip-full", action="store_true")
    args = p.parse_args()
    if args.trials < 2 or (args.out and args.out.exists()):
        p.error("Use at least two trials and a fresh destination")
    rows = []
    for i in range(args.trials):
        row = experiment(
            args.seed + 1009 * i, shots=args.shots, readout=args.readout, full=not args.skip_full
        )
        rows.append(row)
        print(
            i,
            row["seed"],
            [
                (key, round(d["unseen_input_rmse"], 6), round(d["cpu_seconds"], 4))
                for key, d in row["methods"].items()
            ],
            flush=True,
        )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    data = dict(
        kind="CPU simulated Pauli outcomes",
        fresh_hardware_queries=0,
        peak_process_bytes=peak,
        summary=summary(rows),
        trials=rows,
    )
    print(json.dumps(data["summary"], indent=2))
    if args.out:
        with args.out.open("x") as stream:
            json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
