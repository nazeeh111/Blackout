"""Fresh, paired study of the stratified stage. Run as a module from the checkout."""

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
from benchmarks import decision as base
from blackout import Circuit, Update, Validation
from blackout._confidence import payment
from blackout._io import read, write
from blackout.strata import Strata

OFFSET = 921400
BLOCK = 2048
CAP = 131072
METHODS = ("fixed", "prior", "stratified", "neyman", "paired")


class Source(base.Source):
    def __init__(self, i, *, offset=OFFSET):
        j = i % 16
        k = i // 16
        super().__init__(k * 12, offset=offset + i - k * 12)
        self.multi = j >= 8
        self._error = 0 if j < 4 else (0.005, 0.01, 0.02, 0.04)[j % 4]
        self._signal = 0 if j >= 12 or j == 1 else -0.5 if j == 2 else 0.5
        self.truth = self._signal * self.eta
        self.family = "incompatible" if self.multi else "defects" if j >= 4 else "aligned"
        if self.multi:
            a, b, c = [r[0] for r in self.axes]
            self.axes = (*self.axes[:2], (c, c, 0), (c, c, 1), (c, c, 2))
            name = "XYZ"[c]
            self.paulis = self.paulis[:2] + [f"{name}0 {name}1 {e}2" for e in "XYZ"]
            coefficients = np.random.default_rng([self.seed, 8]).dirichlet([1, 2, 3])
            self.weights = (*self.weights[:2], *(self.sign[2] * self.eta * coefficients))
            # Rotate by pi around an axis perpendicular to the weighted
            # correction. A unitary cannot reverse all three Pauli axes.
            angle = math.atan2(coefficients[1], coefficients[0])
            model = Circuit(3)
            getattr(model, "xyz"[c])(0)
            model.rz(2, -angle).y(2).rz(2, angle)
            loss = {w: float(x / 2) for w, x in zip(self.paulis, self.weights, strict=True)}
            self.update = Update.between(self.name, Circuit(3), model, loss)

    def probabilities(self, basis):
        if self.multi:
            # Equal X, Y and Z marginals. Each copy uses exactly one of
            # these axes, with its own independent draw.
            basis = (*basis[:2], self.axes[0][2])
        return super().probabilities(basis)


def paired(src, case, device, seed):
    """One tuple from each of the settings. Check a mixture at complete blocks."""
    lab = case.lab
    query = case.inspect()
    offer = case._opening(query, lab.power(query, gain=case.gain, miss=case.miss))
    if offer:
        ticket = lab.start(offer)
        result = lab.resume(ticket.collect(device.acquire, chunk=base.CHUNK))
        lab.verify(result)
        if result.status == "better":
            return "approve" if offer.comparison.question == query.question else "hold"
    level = payment(base.LEVEL, 1 + lab.costs["acquisitions"])
    threshold = math.log(2 / level)
    size = len(src.axes)
    chunk = BLOCK // size
    rates = 2.0 ** (-np.arange(1, 16))
    cash = np.zeros((2, len(rates)))
    total = sum(map(abs, src.weights))
    for _ in range(CAP // (chunk * size)):
        gain = np.zeros(chunk)
        for j, (basis, w) in enumerate(zip(src.axes, src.weights, strict=True)):
            outcome = device.counts(basis, chunk, stage="block")
            signs = np.array([1 - 2 * ((k & (7 if j >= 2 else 3)).bit_count() & 1) for k in range(8)])
            gain += w * device.rng.permutation(np.repeat(signs, outcome))
        for side, row in enumerate((gain / total, (src.target - gain) / (total - src.target))):
            cash[side] += np.log1p(rates[:, None] * row).sum(axis=1)
            if np.logaddexp.reduce(cash[side]) - math.log(len(rates)) > threshold + 1e-9:
                return "hold" if side else "approve"
    return base.fixed(
        src, device, level=payment(base.LEVEL, 2 + lab.costs["acquisitions"]), miss=0.075, seed=seed
    )[0]


def trial(src, log, method):
    # The same per-source stream couples all shared openings. The
    # independently drawn terminal allocations use role-specific seeds.
    seed = 10 * src.seed + METHODS.index(method)
    dev = base.Device(src, "fixed" if method == "fixed" else "envelope")
    if method == "fixed":
        verdict, _ = base.fixed(src, dev, seed=seed)
        return dict(
            training=dev.shots, calls=dev.queries + len(src.axes), verdict=verdict, bill=dev.bill()
        )
    lab, c = base.initial(src, log)
    terms = dict(c.question.terms)
    if set(terms) != set(src.paulis) or any(
        abs(terms[w] - v) > 1e-12 for w, v in zip(src.paulis, src.weights, strict=True)
    ):
        raise ValueError("Gate realization differs from intended observable")
    case = Validation(
        lab,
        c,
        gain=src.target,
        miss=0.075,
        early=base.EARLY,
        balanced=0 if method == "prior" else CAP,
        block=BLOCK,
        allocation="neyman" if method == "neyman" else "information",
        chunk=base.CHUNK,
        seed=seed,
    )
    if method == "paired":
        verdict = paired(src, case, dev, seed)
    else:

        def measured(job):
            stage = "block" if isinstance(lab.pending, Strata) else None
            return dev.acquire(job, stage=stage)

        case.run(measured)
        status, proof = case.decision()
        lab.verify(proof)
        for doc in case.proofs:
            lab.verify(doc)
        verdict = {"better": "approve", "below_target": "hold"}.get(status, status)
        if lab.costs["additional"] != dev.shots or lab.costs["queries"] != dev.queries:
            raise ArithmeticError("Missing charge")
    if dev.shots > base.CAP:
        raise ArithmeticError("Exceeded cap")
    return dict(
        training=dev.shots + 2 * base.PILOT,
        calls=dev.queries + 2 + len(src.axes),
        verdict=verdict,
        bill=dev.bill(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--work", type=Path, help="Optional per-source receipts for interrupted runs")
    args = parser.parse_args()
    if args.out.exists() or args.profile and args.profile.exists():
        raise FileExistsError("Choose new output paths")
    if args.work:
        args.work.mkdir(exist_ok=True, parents=True)
        files = [
            Path(__file__),
            Path(base.__file__),
            *sorted(Path(blackout.__file__).parent.glob("*.py")),
        ]
        context = dict(
            files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            numpy=np.__version__,
            python=sys.version.split()[0],
        )
        path = args.work / "context.json"
        if path.exists():
            if read(path) != context:
                raise ValueError("Changed runtime or sources. Use a new directory.")
        elif any(args.work.iterdir()):
            raise ValueError("Use an empty work directory")
        else:
            write(path, context)
    records = []
    elapsed = Counter()
    for i in range(48):
        start = time.process_time()
        src = Source(i)
        log = src.pilot()
        elapsed["setup"] += time.process_time() - start
        methods = {}
        for method in METHODS:
            path = args.work / f"{i}-{method}.json" if args.work else None
            if path and path.exists():
                entry = read(path)
                if entry["seed"] != src.seed or entry["method"] != method:
                    raise ValueError("Unexpected saved method")
                methods[method] = entry["result"]
                elapsed[method] += entry["seconds"]
            else:
                start = time.process_time()
                methods[method] = trial(src, log, method)
                cost = time.process_time() - start
                elapsed[method] += cost
                if path:
                    write(
                        path, dict(seed=src.seed, method=method, result=methods[method], seconds=cost)
                    )
        start = time.process_time()
        audit = src.audit()
        elapsed["audit"] += time.process_time() - start
        records.append(
            dict(
                seed=src.seed,
                family=src.family,
                eta=src.eta,
                defect=src._error,
                gain=src.truth,
                audit_shots=base.AUDIT * len(src.axes),
                audit=round(audit, 12),
                methods=methods,
            )
        )
        print(i, src.family, [(r["training"], r["verdict"]) for r in methods.values()], flush=True)
    write(
        args.out,
        dict(
            format="blackout.stratified-study/1",
            pilot=2 * base.PILOT,
            cap=CAP,
            block=BLOCK,
            level=base.LEVEL,
            records=records,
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
