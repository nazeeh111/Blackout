"""Retrospective readout test on an unmodified, user-supplied Forte archive."""

from __future__ import annotations

import argparse
import math
import resource
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from blackout import Lab, Shadows
from blackout._betting import _lower
from blackout._confidence import score_interval
from blackout._io import write
from blackout.audit import check
from blackout.forte import SHA256, forte

PILOT = 200
CAP = 1200
AUDIT = 1100
CHUNK = 50
WIDTH = 0.20
ALPHA = 0.05
METHODS = ("fixed", "dedicated", "lab")


def counts(values, n):
    return {format(i, f"0{n}b"): v for i, v in Counter(values.tolist()).items()}


def gain(values, n, mask):
    """Integer decrease in the number of neighboring disagreements."""
    edges = (mask ^ (mask >> 1)) & ((1 << (n - 1)) - 1)
    k = edges.bit_count()
    return np.fromiter(
        (2 * ((x ^ (x >> 1)) & edges).bit_count() - k for x in values.tolist()), dtype=int
    )


def direct(samples, span, n, *, sequential):
    """One frozen statistic. Spend all of alpha on that one question."""
    if not span:
        return 0, 0.0, 0.0
    radius = span / (n - 1)
    if 2 * radius <= WIDTH:
        return 0, -radius, radius
    price = ALPHA / 2 if sequential else ALPHA
    for k in range(CHUNK, CAP + 1, CHUNK):
        lo, hi = -radius, radius
        if sequential:
            x = (span + samples[:k]) / (2 * span)
            levels, multiplicity = np.unique(x, return_counts=True)
            lo += 2 * radius * _lower(levels, multiplicity, 4 / ALPHA)
            hi -= 2 * radius * _lower(1 - levels, multiplicity, 4 / ALPHA)
        if k == CAP or (
            not sequential and 2 * radius * math.sqrt(2 * math.log(2 / price) / k) <= WIDTH
        ):
            a, b = score_interval(
                Fraction(int(samples[:k].sum()), n - 1), k, 0, -radius, radius, price, 0.0
            )
            lo, hi = max(lo, a), min(hi, b)
        if hi - lo <= WIDTH or k == CAP:
            return k, lo, hi
    raise RuntimeError("incomplete study")


def make_lab(record, values):
    n = record.wires
    log = Shadows.from_qiskit(
        [counts(values, n)],
        [[2] * n],
        source=record.source + "-balanced",
        run="reconstructed-pilot",
        provenance="archive",
    )
    lab = Lab(log, anytime=True, batch=CAP, budget=CAP, max_rank=1, steps=160)
    h = {f"Z{i} Z{i + 1}": -0.5 / (n - 1) for i in range(n - 1)}
    fit = lab.align(h, empirical=True)
    check(fit.dump())
    return lab, fit


def continuing(lab, fit, available):
    n = lab.initial.wires
    c = fit.select(lab).comparison
    check(c.dump())
    if c.status in ("conflict", "unchecked"):
        raise ArithmeticError("Unchecked pilot")
    f = None
    if c.upper - c.lower > WIDTH:
        # This experiment asks for precision even when the sign is known.
        # Center the decision threshold inside the old interval.
        q = fit.select(lab, margin=(c.lower + c.upper) / 2).comparison
        ticket = lab.ask(q)
        if not ticket or ticket.basis != (2,) * n:
            raise ArithmeticError("Unsupported archival readout")
        f = lab.forecast
        check(f.dump())

        def receive(piece):
            block = available[piece.offset : piece.offset + piece.shots]
            return piece.reply(counts(block, n), job=piece.token)

        lab.resume(ticket.collect(receive, chunk=CHUNK, width=WIDTH))
        c = fit.select(lab).comparison
        check(c.dump())
        if c.status in ("conflict", "unchecked"):
            raise ArithmeticError("Inconsistent return")
    return (lab.costs["additional"], c.lower, c.upper), f, c


def summarize(k, lo, hi):
    return dict(
        attempts=k,
        lower=round(float(lo), 9),
        upper=round(float(hi), 9),
        passed=bool(hi - lo <= WIDTH + 1e-9),
        accept=bool(lo > 0),
    )


def trial(r):
    t = time.process_time()
    sample = r.balanced(seed=281217 + r.index).ravel()
    pilot, available, audit = np.split(sample, [PILOT, PILOT + CAP])
    n = r.wires
    lab, fit = make_lab(r, pilot)
    mask = int(fit.mask, 2)
    edges = (mask ^ (mask >> 1)) & ((1 << (n - 1)) - 1)
    d = edges.bit_count()
    data = gain(available, n, mask)
    times = {"training_and_input": time.process_time() - t}
    methods = {}
    for method in METHODS:
        start = time.process_time()
        if method == "lab":
            answer, _, _ = continuing(lab, fit, available)
        else:
            answer = direct(data, d, n, sequential=method == "dedicated")
        methods[method] = summarize(*answer)
        times[method] = time.process_time() - start
    assert len(audit) == AUDIT and lab.costs["queries"] * CHUNK == lab.costs["additional"]
    alt = sum(1 << j for j in range(1, n, 2))
    return dict(
        row=r.index,
        family=r.family,
        wires=n,
        reversed=d,
        mask=fit.mask,
        robust_optimum=round(fit.optimum, 9),
        audit_change=int(gain(audit, n, mask).sum()),
        alternating_change=int(gain(audit, n, alt).sum()),
        methods=methods,
    ), times


def summary(records):
    y = np.array([r["audit_change"] / ((r["wires"] - 1) * AUDIT) for r in records])
    alt = np.array([r["alternating_change"] / ((r["wires"] - 1) * AUDIT) for r in records])
    result = dict(
        records=len(records),
        mean_gain=round(float(y.mean()), 7),
        alternating=round(float(alt.mean()), 7),
    )
    for method in METHODS:
        values = [r["methods"][method] for r in records]
        attempts = sum(v["attempts"] for v in values)
        mid = np.array([(v["lower"] + v["upper"]) / 2 for v in values])
        result[method] = dict(
            comparison=attempts,
            total=attempts + len(values) * (PILOT + AUDIT),
            reads=sum(
                (1 if method == "fixed" else v["attempts"] // CHUNK) for v in values if v["attempts"]
            ),
            failed=sum(not v["passed"] for v in values),
            held_out_mae=round(float(abs(mid - y).mean()), 7),
            deployed_gain=round(float(np.mean(y * [v["accept"] for v in values])), 7),
            deployed=sum(v["accept"] for v in values),
            negative_audits=sum(bool(v["accept"] and a < 0) for v, a in zip(values, y, strict=True)),
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--row", type=int, action="append", help="Optional individual record index")
    p.add_argument("--profile", type=Path)
    args = p.parse_args()
    if args.out.exists() or (args.profile and args.profile.exists()):
        raise FileExistsError("Choose new output paths")
    start = time.process_time()
    inputs = forte(args.archive)
    runtime = Counter(load=time.process_time() - start)
    records = []
    for record in inputs:
        if record.wires < 10 or (args.row and record.index not in args.row):
            continue
        out, times = trial(record)
        records.append(out)
        runtime.update(times)
        print(
            record.index,
            record.family,
            record.wires,
            [x["attempts"] for x in out["methods"].values()],
            flush=True,
        )
    if not records:
        raise ValueError("Use records with at least ten wires")
    groups = {"all": summary(records)}
    for key in sorted({v["family"] for v in records}):
        groups[key] = summary([v for v in records if v["family"] == key])
    obj = dict(
        format="blackout.forte/1",
        archive_sha256=SHA256,
        original_records=len(inputs),
        original_attempts=sum(k for r in inputs for v in r.variants for _, k in v),
        excluded_below_ten=sum(r.wires < 10 for r in inputs),
        alpha=ALPHA,
        width=WIDTH,
        pilot=PILOT,
        audit=AUDIT,
        cap=CAP,
        chunk=CHUNK,
        groups=groups,
        records=records,
    )
    write(args.out, obj)
    print(groups)
    if args.profile:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write(
            args.profile,
            dict(
                cpu_seconds=dict(runtime), peak_bytes=peak * (1 if sys.platform == "darwin" else 1024)
            ),
        )


if __name__ == "__main__":
    main()
