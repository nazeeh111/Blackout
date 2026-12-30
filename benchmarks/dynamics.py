"""Reproduce the local-dynamics study. All sources here are simulations."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
import tracemalloc
from pathlib import Path

import numpy as np

from blackout import IsingKernel
from blackout.dynamics import chain, learn, local_prediction, local_words, paired_bases, product_inputs
from blackout.shadows import compare
from blackout.sources import simulate_chain


def _rmse(x):
    return float(np.sqrt(np.mean(np.square(x))))


def _affine_fit(probes, target, test):
    """Minimum-norm affine correction to the identity, separately per site."""
    learned = []
    for k in range(probes.shape[1]):
        x = np.column_stack([np.ones(len(probes)), probes[:, k]])
        y = np.column_stack([np.ones(len(test)), test[:, k]])
        correction = np.linalg.lstsq(x, target[:, k] - probes[:, k], rcond=1.0e-10)[0]
        learned.append(test[:, k] + y @ correction)
    return np.stack(learned, axis=1)


def campaign(seed, wires=16, per_probe=4096):
    # Two fixed product inputs and twenty fresh inputs, all generated
    # independently of the unknown field/coupling angles.
    inputs = product_inputs(wires, seed=seed)
    theta = np.random.default_rng(seed + 1).uniform(-0.60, 0.60, 2 * wires - 1)
    test = product_inputs(wires, 20, seed=seed + 31)
    truth = local_prediction(test, theta)
    bases = paired_bases(wires)
    output = {"seed": seed, "identity": _rmse(truth - test)}
    start = time.perf_counter()
    logs = [
        simulate_chain(p, theta, per_probe, seed=seed + 2 + i, source=f"input-{i}")
        for i, p in enumerate(inputs)
    ]
    train, audit = zip(*(s.split(s.n * 4 // 5) for s in logs), strict=True)
    fit = learn(inputs, train, engine="factor")
    diag = IsingKernel(wires)
    loss = diag.match(inputs, train, words=fit.terms)
    # These weights and both parameter vectors are frozen before audit.
    change = loss.change(np.zeros(len(theta)), fit.fit.angles)
    bound = compare(change, audit, method="frozen", alpha=0.01)
    singles = local_words(wires)
    held_train = np.stack([s.moments(singles) for s in train]).reshape(inputs.shape)
    held = np.stack([s.moments(singles) for s in audit]).reshape(inputs.shape)
    only = learn(inputs, train, initial=np.zeros(len(theta)), observables=singles, engine="factor")
    alt_logs = [
        simulate_chain(
            p, theta, per_probe * 4 // 5, seed=seed + 4 + i, schedule=bases, source=f"cut-{i}"
        )
        for i, p in enumerate(inputs)
    ]
    sparse = learn(inputs, alt_logs, observables="supported", engine="factor")
    output.update(
        training=fit.accounting["total"],
        audit=sum(t.n for t in audit),
        conservative_audit=bound.dump(),
        initial_guess=_rmse(local_prediction(test, fit.initial) - truth),
        matched_single_site=_rmse(local_prediction(test, only.fit.angles) - truth),
        matched_affine=_rmse(_affine_fit(inputs, held_train, test) - truth),
        fitted=_rmse(local_prediction(test, fit.fit.angles) - truth),
        same_input_sample_rmse=_rmse(local_prediction(inputs, fit.fit.angles) - held),
        paired_shots=sparse.accounting["total"],
        paired_bases=len(bases),
        paired_rmse=_rmse(local_prediction(test, sparse.fit.angles) - truth),
        steps=fit.fit.steps,
        failed_trials=fit.fit.rejected,
        evaluations=fit.fit.evaluations,
        comparison_evaluations=dict(single_site=only.fit.evaluations, paired=sparse.fit.evaluations),
        comparison_failed_trials=dict(single_site=only.fit.rejected, paired=sparse.fit.rejected),
        wall_seconds=time.perf_counter() - start,
    )
    return output


def scaling(wires, layout, reps=8):
    edges = chain(wires) if layout == "chain" else tuple((0, j) for j in range(1, wires))
    x = product_inputs(wires, 2, seed=29)
    theta = np.random.default_rng(334).normal(0.0, 0.12, size=wires + len(edges))
    tracemalloc.start()
    start = time.perf_counter()
    kernel = IsingKernel(wires, edges)
    # Timing exercise only. No inferred deployment quality for wide layouts.
    y = kernel.predict(theta, x)
    model = kernel.match(x, y)
    used = time.perf_counter() - start
    t = theta + 0.001
    value, grad = model.value_and_grad(t)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    indices = [0, wires - 1, wires, len(t) - 1]
    err = []
    for i in indices:
        h = np.zeros_like(theta)
        h[i] = 1.0e-6
        diff = (model(t + h) - model(t - h)) / (2.0e-6)
        err.append(abs(float(grad[i] - diff)))
    times = []
    for _ in range(reps):
        begin = time.perf_counter()
        model.value_and_grad(t)
        times.append(time.perf_counter() - begin)
    if not np.isfinite(value) or not np.isfinite(grad).all() or max(err) > 2.0e-8:
        raise ArithmeticError("Gradient mismatch")
    return dict(
        layout=layout,
        **kernel.stats(),
        probes=len(x),
        setup_seconds=used,
        median_step_seconds=statistics.median(times),
        timed_steps=len(times),
        traced_peak_bytes=peak,
        max_four_coordinate_error=max(err),
        sampled_shots=0,
    )


def run(seeds):
    t = time.perf_counter()
    rows = [campaign(33 + 1009 * j) for j in range(seeds)]
    cases = [scaling(n, g) for n in (16, 128, 1024) for g in ("chain", "star")]
    means = {
        k: statistics.fmean(float(row[k]) for row in rows)
        for k in (
            "identity",
            "matched_single_site",
            "matched_affine",
            "initial_guess",
            "fitted",
            "paired_rmse",
            "same_input_sample_rmse",
        )
    }
    return dict(
        kind="CPU simulation and exact algebra timing",
        python=platform.python_version(),
        numpy=np.__version__,
        architecture=platform.machine(),
        fresh_hardware_queries=0,
        campaigns=rows,
        mean_rmse=means,
        scaling=cases,
        wall_seconds=time.perf_counter() - t,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    data = run(args.seeds)
    if args.out:
        with args.out.open("x") as stream:
            json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    print(json.dumps(data["mean_rmse"], indent=2))
    for row in data["scaling"]:
        print(row["layout"], row["wires"], row["median_step_seconds"], row["traced_peak_bytes"])
