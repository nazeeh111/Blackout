"""Price paired signs and decide which circuit to measure after a local pilot."""

from __future__ import annotations

import argparse
import hashlib
import math
import resource
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

import blackout
from blackout import Circuit, Lab, Parities, ParityLog, Update
from blackout._io import read, write
from blackout.datasets import phoenix_pair

from .joint_limits import AUDIT, BLOCK, GAIN, local_draw, readout

OFFSET = 834200
PILOT = 2048
CAL = 16
GROUPS = ("rare", "shifted", "noise", "full", "empty")
METHODS = ("choice", "fixed", "sequential")
PRICE = dict(overhead=8.0, entangler=0.5)


def proposal(log, tv, calibration=CAL):
    lab = Lab(log, anytime=True, budget=1000000, batch=1000000, tv=tv, calibration_shots=calibration)
    change = Update.between(log.source, Circuit(2), Circuit(2).h(0).h(1), {"Z0 Z1": -0.5})
    q = change.select(lab, anchors=()).comparison
    return lab, change, q


def pilot(count, tv):
    return ParityLog(
        "updates",
        2,
        (Parities("local-y", "Y0 Y1", int(count), PILOT - int(count)),),
        "simulation",
        CAL,
        2 * tv,
    )


def collect(lab, ticket, instrument, d, m, rng):
    def acquire(job):
        table = (
            readout(d, m, rng, job)
            if instrument == "joint"
            else local_draw(job.basis, job.shots, rng, d)
        )
        return job.reply({format(j, "02b"): int(v) for j, v in enumerate(table) if v}, job=job.token)

    data = acquire(ticket) if instrument == "joint" else ticket.collect(acquire)
    result = lab.resume(data)
    lab.verify(result)


def fixed(method, seed, d, m, tv, rng):
    issued = method == "choice"
    count = int(rng.binomial(PILOT, m)) if issued else 0
    log = pilot(count, tv) if issued else ParityLog("updates", 2, (), "simulation")
    lab, change, q = proposal(log, tv)
    if q.status != "unresolved":
        raise ArithmeticError("The pilot revealed more than the product")
    plan = lab.readout(q, gain=GAIN, **PRICE) if issued else lab.power(q, gain=GAIN, reuse=False)
    kind = plan.selected if issued else "local"
    if kind is None:
        info = lab.verify(plan)
        if info["status"] != "below_target":
            raise ArithmeticError("No paid fallback")
        status = info["status"]
        selected = test = False
    else:
        ticket = lab.start(plan, seed=seed * 10 + int(issued))
        collect(lab, ticket, kind, d, m, rng)
        info = lab.verify(plan)
        if not info["archive_matched"] or info["execution"] != "completed":
            raise ArithmeticError("Unmatched counts")
        test = info["test_passed"]
        fit = change.select(lab, anchors=())
        selected = fit.accepted
        status = lab.verify(fit.comparison)["decision"]
        if selected != (status == "better") or lab.costs["additional"] != ticket.cost:
            raise ArithmeticError("Unconfirmed decision or bill")
    c = lab.costs
    jobs = int(issued) + c["queries"]
    if c["calibration"] != jobs * CAL:
        raise ArithmeticError("Unpaid calibration")
    return dict(
        instrument=kind or "skip",
        status=status,
        selected=selected,
        test=test,
        measurements=c["measurements"],
        calibration=c["calibration"],
        calls=jobs,
        entanglers=ticket.shots if kind == "joint" else 0,
        **(
            dict(
                pilot_plus=count,
                ceiling=plan.ceiling,
                rate=None if plan.joint is None else plan.joint.disagreement,
                local=plan.local.shots,
                joint=None if plan.joint is None else plan.joint.shots,
            )
            if issued
            else {}
        ),
    )


def sequential(d, tv, rng):
    wealth = calls = 0
    settings = set()
    high, low = math.log(80), math.log(0.1)
    x = 2 * tv
    y = GAIN - 2 * tv
    calls_by_block = 0
    status = "unresolved"
    for _ in range(976):
        calls_by_block += BLOCK
        n1 = rng.binomial(BLOCK, 0.5)
        hits = 0
        for axis, n in [(0, n1), (2, BLOCK - n1)]:
            if not n:
                continue
            calls += 1
            settings.add(axis)
            a, b, c, e = local_draw((axis, axis), n, rng, d)
            hits += a + e if axis == 0 else b + c
        wealth += hits * math.log((1 + y) / (1 + x)) + (BLOCK - hits) * math.log((1 - y) / (1 - x))
        if wealth >= high or wealth <= low:
            status = "approve" if wealth >= high else "hold"
            break
    ok = status == "approve"
    return dict(
        instrument="local",
        status=status,
        selected=ok,
        test=ok,
        measurements=calls_by_block,
        calibration=CAL * len(settings),
        calls=calls,
        entanglers=0,
    )


def trial(i):
    group = i // 64
    m = (0.01, 0.05, 0.05, 1.0, 0.0)[group]
    d = GAIN if group < 4 and i % 64 < 32 else 0.0
    tv = 0.0005 if group == 2 else 0.0
    seen = d + (-2 if d else 2) * tv
    seed = OFFSET + i
    costs = {}
    methods = {}
    for j, method in enumerate(METHODS):
        start = time.process_time()
        rng = np.random.default_rng([seed, j])
        methods[method] = (
            sequential(seen, tv, rng)
            if method == "sequential"
            else fixed(method, seed, seen, m, tv, rng)
        )
        costs[method] = time.process_time() - start
    start = time.process_time()
    audit = 0
    rng = np.random.default_rng([seed, 3])
    for axis, sign in ((0, 1), (2, -1)):
        a, b, c, e = local_draw((axis, axis), AUDIT // 2, rng, d)
        audit += sign * int(a + e - b - c)
    costs["audit"] = time.process_time() - start
    return dict(
        seed=seed, group=GROUPS[group], gain=d, rate=m, tv=tv, audit=audit / AUDIT, methods=methods
    ), costs


def grid():
    entries = []
    for tv in (0.0, 0.0005):
        lab, _, q = proposal(ParityLog("nominal", 2, (), "simulation"), tv, 0)
        for rate in (0.02, 0.05, 0.1, 0.25, 1.0):
            plan = lab.joint(q, gain=GAIN, disagreement=rate, matched=True)
            report = lab.verify(plan)
            print(
                "bracket",
                tv,
                rate,
                report.get("noisy_copy_lower", report.get("nominal_fresh_joint_lower")),
                plan.shots,
                flush=True,
            )
            entries.append(plan.dump())
    return entries


def hardware(path, folder=None):
    cases = []
    if folder:
        folder.mkdir(parents=True, exist_ok=False)
    for tv in (0.0, 0.0005, 0.001, 0.002, 0.0025):
        log = phoenix_pair(path, bias_bound=2 * tv)
        lab, _, q = proposal(log, tv)
        plan = lab.readout(q, gain=GAIN, **PRICE)
        data = lab.verify(plan)
        cases.append(
            dict(
                tv=tv,
                external_attempts=log.n,
                status=plan.status,
                selected=plan.selected,
                calibration_added=0,
                source=log.source,
                local=plan.local.shots,
                joint=None if not plan.joint else plan.joint.shots,
                rate=None if not plan.joint else plan.joint.disagreement,
                prices=data["priced_costs"],
            )
        )
        if folder:
            dest = folder / f"case-{round(tv * 10000)}"
            log.save(dest / "archive.json")
            lab.save(dest / "study.json")
            plan.save(dest / "choice.json")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument(
        "--work", type=Path, help="Use per-trial receipts to resume an interrupted cohort"
    )
    parser.add_argument(
        "--phoenix", type=Path, help="Instead of the simulations, replay a private Phoenix file"
    )
    parser.add_argument("--export", type=Path, help="Write private Phoenix certificates")
    args = parser.parse_args()
    if any(f and f.exists() for f in (args.out, args.profile, args.export)):
        parser.error("Use new output paths")
    elapsed = Counter()
    if args.phoenix:
        start = time.process_time()
        doc = dict(format="blackout.paired-replay/1", cases=hardware(args.phoenix, args.export))
        elapsed["replay"] = time.process_time() - start
    else:
        if args.export:
            parser.error("Export requires --phoenix")
        if args.work:
            files = [
                Path(__file__),
                Path(__file__).with_name("joint_limits.py"),
                *sorted(Path(blackout.__file__).parent.glob("*.py")),
            ]
            hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
            context = dict(source=hashes, numpy=np.__version__)
            marker = args.work / "inputs.json"
            if marker.exists():
                if context != read(marker):
                    raise ValueError("Inputs changed, use another work directory")
            elif args.work.exists() and any(args.work.iterdir()):
                raise ValueError("Unrecognized partial run")
            else:
                write(marker, context)
        rows = []
        for i in range(272):
            key = args.work and args.work / f"{i}.json"
            if key and key.exists():
                receipt = read(key)
                row, prices = receipt["trial"], receipt["timing"]
                if row["seed"] != OFFSET + i:
                    raise ValueError("Different trial")
            else:
                row, prices = trial(i)
                if key:
                    write(key, dict(trial=row, timing=prices))
            rows.append(row)
            elapsed.update(prices)
            print(
                i,
                row["group"],
                [(v["instrument"], v["measurements"], v["selected"]) for v in row["methods"].values()],
                flush=True,
            )
        start = time.process_time()
        table = grid()
        elapsed["brackets"] = time.process_time() - start
        doc = dict(
            format="blackout.matched-study/1",
            records=rows,
            brackets=table,
            pilot=PILOT,
            calibration_per_setting=CAL,
            audit=AUDIT,
            **PRICE,
        )
    write(args.out, doc)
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
