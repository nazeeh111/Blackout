"""Cross-basis transfer on declared IBM archives. See benchmarks/protocol.md."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np

from blackout import CHSH, Archive, Lab, Policy, Task, Trainer
from blackout.datasets import bell, bell_sessions, ibm, zurich
from blackout.geometry import nuclear

ALPHA = 0.05 / (16 * 2 * 8)
SETTINGS = ((0, 0), (1, 1), (2, 2))
LABELS = ("reuse", "fresh", "keep_z")
LAYOUT = Archive("calibrated-axes", "archive")
CLASSIC = CHSH.classical()[1]


def measure(policy):
    return CHSH.compile(policy, LAYOUT)


def audit(held, new, old, bias):
    delta = measure(new) - measure(old)
    c = np.asarray(delta.coef)
    g = sum(c[i] * held.coverage(w).mean for i, w in [(0, "Z0 Z1"), (3, "X0 X1")])
    price = sum(c[i] ** 2 / held.coverage(w).matches for i, w in [(0, "Z0 Z1"), (3, "X0 X1")])
    err = math.sqrt(2 * math.log(2 / ALPHA) * price)
    projected = nuclear(c * np.array([0.0, 1.0, 1.0, 0.0]))
    allowance = bias * (abs(c[0]) + abs(c[3]))
    width = err + projected + allowance
    gain = delta.offset + g
    return dict(
        estimate=float(gain),
        lower=float(gain - width),
        upper=float(gain + width),
        sampling=float(err),
        unobserved=float(projected),
        systematic=float(allowance),
    )


def _rival(log):
    z, y = log.moments(["Z0 Z1", "Y0 Y1"])
    a = math.copysign(1.0, z)
    b = -a * math.copysign(1.0, y)
    return Policy.rotations([0.0, math.pi / 2], [math.atan2(b, a), math.atan2(-b, a)])


def replay(key, bias):
    prior = bell(key, bias_bound=bias)
    active = Lab(prior, alpha=ALPHA, budget=2048, batch=2048, tv=bias / 2, allowed=SETTINGS)
    before = active.policies()
    answer = before
    plan = None
    if before.status != "accept":
        decision = active.policies(candidate=_rival(prior))
        request = active.ask(decision.comparison)
        if request is not None:
            axis = "XYZ"[request.basis[0]]
            basis = axis * 2
            repeat = 0 if basis == "XX" else 1
            row = bell(key, bases=basis, repeats=[repeat]).rows[0]
            if request.terms[0][0] != row.word:
                raise ValueError("No matching archive batch")
            offer = active.forecast
            result = active.resume(request.reply_parity(row.plus, row.minus, job=row.job))
            answer = active.policies()
            plan = dict(
                basis=basis,
                repeat=repeat,
                price=request.shots,
                initial_width=offer.current_width,
                guaranteed_width=offer.guaranteed_width,
                gap=offer.gap,
                realized_width=result.upper - result.lower,
                status=result.status,
            )
    # Direct controls from a separate ZZ repeat. The campaign still paid for the prior.
    x = bell(key, bases=["XX"], repeats=[0]).rows
    z = bell(key, bases=["ZZ"], repeats=[1]).rows
    from blackout import ParityLog

    fresh = Lab(ParityLog(key, 2, x + z, "archive", bias_bound=bias), alpha=ALPHA)
    keep = Lab(ParityLog(key, 2, prior.rows + x, "archive", bias_bound=bias), alpha=ALPHA)
    labs = [active, fresh, keep]
    responses = [answer, fresh.policies(), keep.policies()]
    held = bell(key, bases=["ZZ", "XX"], repeats=[2, 3, 4], bias_bound=bias)
    policies = {}
    for name, model, out in zip(LABELS, labs, responses, strict=True):
        if any(h.job in {r.job for r in model.initial.rows} for h in held.rows):
            raise ValueError("Audit overlaps training")
        shots = model.costs["total"] + (prior.n if name == "fresh" else 0)
        checked = audit(held, out.selected, CLASSIC, bias)
        policies[name] = dict(
            status=out.status,
            controllers=out.selected.dump(),
            audited_score=0.75 + checked["estimate"],
            validated_gain=checked["lower"] > 0.0,
            audit=checked,
            training_lower=out.comparison.lower,
            extra=shots - prior.n,
            total=shots,
            total_with_audit=shots + held.n,
        )
    return dict(
        session=key,
        device=bell_sessions()[key]["device"],
        prior=prior.n,
        offline_status=before.status,
        acquisition=plan,
        held=held.n,
        policies=policies,
        paired={
            name: audit(held, answer.selected, other.selected, bias)
            for name, other in zip(LABELS[1:], responses[1:], strict=True)
        },
    )


def summarize(rows):
    out = {}
    for name in LABELS:
        data = [x["policies"][name] for x in rows]
        out[name] = dict(
            acquired=sum(x["extra"] for x in data),
            total=sum(x["total"] for x in data),
            total_with_audit=sum(x["total_with_audit"] for x in data),
            approved=sum(x["status"] == "accept" for x in data),
            validated=sum(x["validated_gain"] for x in data),
            mean_projection=statistics.mean(x["audited_score"] for x in data),
        )
    return dict(
        sources=len(rows),
        offline_accepted=sum(x["offline_status"] == "accept" for x in rows),
        batches=sum(x["acquisition"] is not None for x in rows),
        results=out,
        paired={
            name: dict(
                mean=statistics.mean(x["paired"][name]["estimate"] for x in rows),
                worst_lower=min(x["paired"][name]["lower"] for x in rows),
                largest_upper=max(x["paired"][name]["upper"] for x in rows),
                within_one_percentage_point=sum(x["paired"][name]["lower"] >= -0.01 for x in rows),
            )
            for name in LABELS[1:]
        },
    )


def stored_menu():
    out = []
    for device in ("fez", "torino", "zurich"):
        archive = ibm(device) if device != "zurich" else zurich()
        for task in (CHSH, Task([[4, 4, 1], [4, -4, 0], [0, 0, 60]])):
            result = Trainer(archive, task).inspect()
            test = ibm(device, "blocked_static") if device != "zurich" else None
            out.append(
                dict(
                    source=device,
                    task=task.weights,
                    decision=result.status,
                    best_classical=str(task.classical()[0]),
                    archive=archive.costs["total"],
                    audit=None if test is None else test.costs["total"],
                    projected=None
                    if test is None
                    else float(task.classical()[0]) + task.compare(test, result.selected).estimate,
                )
            )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    cases = []
    for bias in [0.0, 0.02]:
        rows = []
        for key in bell_sessions():
            rows.append(replay(key, bias))
            record = rows[-1]
            print(
                key,
                bias,
                record["offline_status"],
                [x["status"] for x in record["policies"].values()],
                flush=True,
            )
        summary = summarize(rows)
        cases.append(dict(bias=bias, summary=summary, rows=rows))
        print(json.dumps(summary, indent=2), flush=True)
    document = dict(
        format="blackout.replay/2",
        alpha_per_check=ALPHA,
        kind="hardware archive projection",
        fresh_physical_queries=0,
        archived_calibration="unreported",
        available_bell_shots=315 * 2048,
        available_rotated_shots=98304,
        available_zurich_trials=1048576,
        cases=cases,
        menu=stored_menu(),
    )
    print("Elapsed seconds", round(time.perf_counter() - start, 2), flush=True)
    text = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out is not None:
        with args.out.open("x") as f:
            f.write(text)


if __name__ == "__main__":
    main()
