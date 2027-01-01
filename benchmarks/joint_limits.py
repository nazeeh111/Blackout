"""Circuit decisions with and without an entangling measurement. CPU only."""

from __future__ import annotations

import argparse
import math
import resource
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from blackout import Circuit, Lab, Update
from blackout._io import write

START = 636900
GAIN = 0.01
AUDIT = 4096
BLOCK = 1024
ALPHA = 0.0125
MISS = 0.1
METHODS = ("fixed", "joint", "local_sequential")


def source(i):
    if i < 32:
        return "positive", GAIN, GAIN
    if i < 64:
        return "null", 0.0, 0.00677
    return "wrong_forecast", GAIN, 0.05


def local_draw(basis, n, rng, d):
    if tuple(basis) not in ((0, 0), (2, 2)):
        raise ValueError("Unexpected basis")
    mean = d if basis[0] == 0 else -d
    return rng.multinomial(n, [(1 + mean) / 4, (1 - mean) / 4, (1 - mean) / 4, (1 + mean) / 4])


def readout(d, m, rng, ticket):
    if ticket.circuit().serialize()["ops"] != [["cx", 0, 1], ["h", 0]]:
        raise ValueError("Unexpected Bell readout")
    return rng.multinomial(ticket.shots, [(1 - m) / 2, (m - d) / 2, (m + d) / 2, (1 - m) / 2])


def circuit_test(method, d, m, seed, rng):
    lab = Lab.empty(
        2, source="two-axes", provenance="simulation", anytime=True, budget=200000, batch=200000
    )
    update = Update.between("two-axes", Circuit(2), Circuit(2).h(0).h(1), {"Z0 Z1": -0.5})
    q = update.select(lab, anchors=()).comparison
    entangle = method == "joint"
    plan = (
        lab.joint(q, gain=GAIN, disagreement=GAIN) if entangle else lab.power(q, gain=GAIN, reuse=False)
    )
    if not plan.affordable:
        raise ArithmeticError("No affordable experiment")
    ticket = lab.start(plan, seed=seed)

    def acquire(job):
        counts = readout(d, m, rng, job) if entangle else local_draw(job.basis, job.shots, rng, d)
        return job.reply({format(k, "02b"): int(x) for k, x in enumerate(counts) if x}, job=job.token)

    lab.resume(acquire(ticket) if entangle else ticket.collect(acquire))
    test = lab.verify(plan)
    fit = update.select(lab, anchors=())
    report = lab.verify(fit.comparison)
    if fit.accepted != (report["decision"] == "better") or lab.costs["measurements"] != ticket.shots:
        raise ArithmeticError("Different decision or shot count")
    return dict(
        training=ticket.shots,
        calls=lab.costs["queries"] + 2,
        selected=fit.accepted,
        test=test["test_passed"],
        status=report["decision"],
    )


def early_local(d, rng):
    """Sequential probability ratio test for the same exact ideal contrast."""
    wealth = 0.0
    calls = 0
    for i in range(976):
        x = rng.binomial(BLOCK, 0.5)
        positives = 0
        for axis, n in [(0, x), (2, BLOCK - x)]:
            if n:
                calls += 1
                a, b, c, e = local_draw((axis, axis), n, rng, d)
                positives += a + e if axis == 0 else b + c
        wealth += positives * math.log1p(GAIN) + (BLOCK - positives) * math.log1p(-GAIN)
        if wealth >= -math.log(ALPHA) or wealth <= math.log(MISS):
            passed = bool(wealth >= -math.log(ALPHA))
            return dict(
                training=(i + 1) * BLOCK,
                calls=calls + 2,
                test=passed,
                selected=passed,
                status="approve" if passed else "hold",
            )
    return dict(training=976 * BLOCK, calls=calls + 2, test=False, selected=False, status="unresolved")


def trial(i, elapsed):
    seed = START + i
    family, d, m = source(i)
    results = {}
    for j, method in enumerate(METHODS):
        start = time.process_time()
        rng = np.random.default_rng([seed, 0, j])
        results[method] = (
            early_local(d, rng)
            if method == "local_sequential"
            else circuit_test(method, d, m, seed * 10 + j, rng)
        )
        elapsed[method] += time.process_time() - start
    # Independent common test copies, also charged on failed decisions.
    start = time.process_time()
    audit = 0
    rng = np.random.default_rng([seed, 1])
    for axis, sign in ((0, 1), (2, -1)):
        a, b, c, e = local_draw((axis, axis), AUDIT // 2, rng, d)
        audit += sign * int(a + e - b - c)
    elapsed["audit"] += time.process_time() - start
    return dict(seed=seed, family=family, gain=d, mismatch=m, audit=audit / AUDIT, methods=results)


def prices():
    lab = Lab.empty(
        2, source="nominal", provenance="simulation", anytime=True, budget=1000000, batch=1000000
    )
    q = lab.compare({"X0 X1": 0.5, "Z0 Z1": -0.5})
    for d in (0.2, 0.1, 0.04, 0.02, 0.01, 0.005):
        plan = lab.joint(q, gain=d, disagreement=d)
        lab.verify(plan)
        yield plan.dump()
    for r in (0.01, 0.05, 0.20, 1.0):
        plan = lab.joint(q, gain=0.01, disagreement=r, sequential=True)
        lab.verify(plan)
        yield plan.dump()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", type=Path)
    args = p.parse_args()
    if args.out.exists() or args.profile and args.profile.exists():
        p.error("Use a new output file")
    elapsed = Counter()
    records = []
    for i in range(72):
        row = trial(i, elapsed)
        records.append(row)
        print(row["seed"], row["family"], [x["selected"] for x in row["methods"].values()], flush=True)
    start = time.process_time()
    rules = list(prices())
    elapsed["prices"] += time.process_time() - start
    write(
        args.out,
        dict(
            format="blackout.joint-study/1",
            alpha=ALPHA,
            miss=MISS,
            audit_shots=AUDIT,
            records=records,
            prices=rules,
        ),
    )
    if args.profile:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write(
            args.profile,
            dict(
                cpu_seconds=dict(elapsed), peak_bytes=peak * (1 if sys.platform == "darwin" else 1024)
            ),
        )


if __name__ == "__main__":
    main()
