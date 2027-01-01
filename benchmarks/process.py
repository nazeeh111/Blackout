"""Replay two published one-qubit process records and export verified branches."""

from __future__ import annotations

import argparse
import resource
import sys
import time
from pathlib import Path

import numpy as np

from blackout import ChannelDecision, verify_deployment
from blackout._io import write
from blackout.datasets import tomography

TRAIN = ("X0", "Y0", "Z0")
TEST = ("X1", "Y1", "Z1")
FILES = {"kingston": "hardware_tomography_results.csv", "phoenix": "tomography_phoenix_results.json"}


def scores(m, x, y, noise):
    errors = y - m
    return dict(
        training_mse=float(np.mean((m - x) ** 2)),
        test_mse=float(np.mean(errors**2)),
        adjusted_mse=float(np.mean(errors**2)) - noise,
        worst=float(np.max(abs(errors))),
    )


def comparison(log, decision, path):
    audit = log.verify(decision)
    if not audit["disjoint"] or not audit["predictive"] or audit["cost"] != 18432:
        raise ValueError("Unexpected validation protocol")
    if path:
        decision.save(path)
        restored = ChannelDecision.load(path, log=log)
        if restored.dump() != decision.dump():
            raise ValueError("Changed model on reload")
    return dict(
        gain=decision.empirical, box=audit["box"], interval=audit["interval"], verdict=audit["decision"]
    )


def evaluate(path, destination=None):
    log = tomography(path, predictive=True)
    # Fit every model before accessing the target rows for scoring.
    x = log.response(TRAIN)
    models = {}
    for family, rank in [("isotropic", 4), ("pauli", 4), ("axial", 4)] + [
        ("unital", i) for i in (1, 2, 3, 4)
    ]:
        for robust in (False, True):
            name = f"{family}-{rank}-" + ("robust" if robust else "empirical")
            models[name] = log.fit(labels=TRAIN, family=family, rank=rank, robust=robust)
    y = log.response(TEST)
    noise = float(np.mean((1 - y * y) / 1023))
    rows = {}
    if destination:
        destination.mkdir(parents=True, exist_ok=False)
    for name, model in models.items():
        result = model.evaluate(TEST)
        rival = model.evaluate(TEST, reference=x)
        identity = comparison(log, result, destination and destination / (name + ".json"))
        linear = comparison(log, rival, destination and destination / (name + "-vs-linear.json"))
        if destination and result.status == "better":
            folder = result.export(destination / name)
            verify_deployment(folder, lab=log)
        rows[name] = dict(
            **scores(model.matrix, x, y, noise),
            branches=len(model.weights),
            training_gap=model.gap,
            vs_identity=identity,
            vs_linear=linear,
        )
    return dict(
        source=log.source,
        train=list(TRAIN),
        validation=list(TEST),
        training_shots=log.attempts(TRAIN),
        audit_shots=log.attempts(TEST),
        settings=18,
        additional=0,
        additional_calibration=log.calibration_shots,
        historical_calibration=None,
        alpha=log.alpha,
        bias=log.bias,
        variance=noise,
        identity=scores(np.eye(3), x, y, noise),
        linear=scores(x, x, y, noise),
        models=rows,
    )


def rounded(doc):
    if type(doc) is dict:
        return {k: rounded(v) for k, v in doc.items()}
    if type(doc) is list:
        return [rounded(v) for v in doc]
    if isinstance(doc, float):
        return round(float(doc), 12) + 0.0
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory containing both original tomography files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument(
        "--export", type=Path, help="Private local certificates and executable branches"
    )
    args = parser.parse_args()
    if any(p and p.exists() for p in (args.out, args.profile, args.export)):
        parser.error("Use new output paths")
    elapsed = {}
    jobs = {}
    for device, file in FILES.items():
        start = time.process_time()
        jobs[device] = evaluate(args.data / file, args.export and args.export / device)
        elapsed[device] = time.process_time() - start
        for name, entry in jobs[device]["models"].items():
            print(
                device,
                name,
                f"{entry['test_mse']:.7f}",
                entry["vs_identity"]["verdict"],
                entry["vs_linear"]["verdict"],
                flush=True,
            )
    write(args.out, rounded(dict(format="blackout.process-study/1", jobs=jobs)))
    if args.profile:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write(
            args.profile,
            dict(cpu_seconds=elapsed, peak_bytes=peak * (1 if sys.platform == "darwin" else 1024)),
        )


if __name__ == "__main__":
    main()
