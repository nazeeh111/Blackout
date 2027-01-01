"""Paired CPU validation of small circuit corrections. See decision_protocol.md."""

from __future__ import annotations

import argparse
import itertools
import resource
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from blackout import Circuit, Lab, Shadows, Update
from blackout._io import write
from blackout.stream import Portion

METHODS = ("fixed", "envelope", "width", "specialist")
LEVEL = 0.025
EARLY = 4096
CHUNK = 64
CAP = 1_000_000
PILOT = 24
AUDIT = 512
OFFSET = 845300
FAMILIES = ("aligned",) * 4 + ("boundary",) * 2 + ("reverse",) * 2 + ("defects",) * 4


class Source:
    """A mixture of simultaneous eigenstates. Only the sampler sees the law."""

    def __init__(self, i, *, offset=OFFSET):
        self.seed = offset + i
        self.name = f"simulation-{self.seed}"
        self.family = FAMILIES[i % 12]
        self.eta = (0.01, 0.02, 0.04)[i // 12]
        self.target = self.eta / 2
        rng = np.random.default_rng([self.seed, 0])
        a, b, c = map(int, rng.permutation(3))
        z = int(rng.integers(3))
        self.sign = tuple(map(int, rng.choice([-1, 1], 3)))
        self.axes = ((a, a, z), (b, b, z), (c, c, z))
        self.paulis = [f"{'XYZ'[p]}0 {'XYZ'[p]}1" for p in (a, b, c)]
        self.paulis[2] += f" {'XYZ'[z]}2"
        self.weights = tuple(s * w for s, w in zip(self.sign, (0.5, -0.5, self.eta), strict=True))
        loss = {w: x / 2 for w, x in zip(self.paulis, self.weights, strict=True)}
        change = Circuit(3)
        getattr(change, "xyz"[c])(0)
        getattr(change, "xyz"[(z + 1) % 3])(2)
        self.update = Update.between(self.name, Circuit(3), change, loss)
        self._laws = {}
        self._error = 0.02 if self.family == "defects" else 0.0
        self._signal = {"reverse": -0.5, "boundary": 0.0}.get(self.family, 0.5)
        self.truth = self._signal * self.eta

    def probabilities(self, basis):
        basis = tuple(basis)
        if basis in self._laws:
            return self._laws[basis]
        probs = np.zeros(8)
        signs = self.sign
        for a, b, c in itertools.product((-1, 1), repeat=3):
            chance = (self._error if a < 0 else 1 - self._error) * (
                self._error if b < 0 else 1 - self._error
            )
            chance *= 0.5 * (1 + c * self._signal)
            if not chance:
                continue
            parity = (a * signs[0], b * signs[1], -a * b * signs[0] * signs[1])
            last = c * signs[2] * parity[2]
            correlation = 0
            for j, axes in enumerate(self.axes[:3]):
                if basis[:2] == axes[:2]:
                    correlation = parity[j]
            if basis[2] != self.axes[0][2]:
                last = 0
            for code in range(8):
                x = 1 - 2 * ((code ^ (code >> 1)) & 1)
                z = 1 - 2 * (code >> 2)
                probs[code] += chance * (1 + x * correlation) * (1 + z * last) / 8
        if abs(probs.sum() - 1) > 1e-12 or probs.min() < 0:
            raise ArithmeticError("Inconsistent simulated measurement")
        self._laws[basis] = probs
        return probs

    def draw(self, basis, n, rng):
        return rng.multinomial(n, self.probabilities(basis))

    def pilot(self):
        rng = np.random.default_rng([self.seed, 1])
        counts = []
        for setting in self.axes[:2]:
            row = self.draw(setting, PILOT, rng)
            counts.append({format(j, "03b"): int(k) for j, k in enumerate(row) if k})
        return Shadows.from_qiskit(
            counts, self.axes[:2], source=self.name, run="pilot", provenance="simulation"
        )

    def audit(self):
        rng = np.random.default_rng([self.seed, 2])
        estimates = []
        for word, row, x in zip(self.paulis, self.axes, self.weights, strict=True):
            counts = self.draw(row, AUDIT, rng)
            # Read support from the observable. Several corrections can act
            # on the third wire, even when each requires a separate basis.
            mask = sum(1 << int(t[1:]) for t in word.split())
            signs = [1 - 2 * ((k & mask).bit_count() & 1) for k in range(8)]
            estimates.append(x * (counts @ signs) / AUDIT)
        return float(sum(estimates))


class Device:
    """Each simulated call is charged, including an unsuccessful check."""

    def __init__(self, src, name):
        self.draw = src.draw
        self.rng = np.random.default_rng([src.seed, 3, METHODS.index(name)])
        self.shots = self.queries = 0
        self.seen = set()
        self.width = len(src.axes)
        self.orders = {"screen": [], "block": [], "terminal": []}

    def bill(self):
        screen = self.orders["screen"]
        block = self.orders["block"]
        terminal = self.orders["terminal"]
        rounds, rest = divmod(len(block), self.width)
        allocation = block[: self.width]
        if (
            any(x != CHUNK for x in screen)
            or rest
            or allocation * rounds != block
            or self.queries != sum(map(len, self.orders.values()))
            or self.shots != sum(sum(x) for x in self.orders.values())
        ):
            raise ArithmeticError("Unreconciled device orders")
        return dict(screen_jobs=len(screen), blocks=rounds, allocation=allocation, terminal=terminal)

    def counts(self, basis, n, *, stage="screen"):
        self.orders[stage].append(int(n))
        self.shots += n
        self.queries += 1
        return self.draw(basis, n, self.rng)

    def acquire(self, job, *, stage=None):
        if job.token in self.seen:
            raise ValueError("Repeated physical job")
        self.seen.add(job.token)
        if stage is None:
            stage = "screen" if isinstance(job, Portion) else "terminal"
        counts = self.counts(job.basis, job.shots, stage=stage)
        return job.reply({format(j, "03b"): int(k) for j, k in enumerate(counts) if k}, job=job.token)


def initial(src, log, alpha=LEVEL):
    opts = dict(batch=CAP, budget=CAP, alpha=alpha, anytime=True)
    lab = (
        Lab(log, **opts)
        if log is not None
        else Lab.empty(3, source=src.name, provenance="simulation", **opts)
    )
    comparison = src.update.select(lab, anchors=()).comparison
    return lab, comparison


def fixed(src, device, *, level=LEVEL, miss=0.10, seed):
    # Only the precommitted fixed rule is used. The whole requested
    # false-approval allowance goes to the first score, alpha / 4.
    lab, query = initial(src, None, alpha=4 * level)
    plan = lab.power(query, gain=src.target, miss=miss, reuse=False)
    if not plan.affordable or plan.status != "minimum":
        raise ArithmeticError("Fixed comparator does not have its certified cap")
    request = lab.start(plan, seed=seed)
    final = lab.resume(request.collect(device.acquire))
    lab.verify(final)
    test = lab.verify(plan)["test_passed"]
    return ("approve" if test else "hold"), bool(test and final.status != "better")


def terminal(src, lab, comparison, device, seed):
    if comparison.status != "unresolved":
        return comparison
    plan = lab.power(comparison, gain=src.target, miss=0.075)
    if not plan.affordable:
        return comparison
    ticket = lab.start(plan, seed=seed)
    answer = lab.resume(ticket.collect(device.acquire))
    lab.verify(plan)
    return answer


def width(src, case, device, seed):
    lab = case.lab
    c = case.inspect()
    # Give the width comparator the same ranking of which side to try.
    proposals = []
    for answer in (c, lab._view(case._reverse)[0]):
        item = lab.envelope(answer, shots=EARLY)
        if item and item.estimated_growth > 0:
            proposals.append(item)
    if proposals:
        preferred = max(proposals, key=lambda d: d.estimated_growth).comparison
        request = lab.ask(preferred, shots=EARLY)
        if request:
            lab.verify(lab.forecast)
            early = lab.resume(request.collect(device.acquire, chunk=CHUNK))
            lab.verify(early)
            if early.status == "better":
                return "approve" if preferred.question == c.question else "hold"
    current = case.inspect()
    if current.status in ("conflict", "unchecked"):
        return current.status
    if current.upper < src.target:
        return "hold"
    answer = terminal(src, lab, current, device, seed)
    lab.verify(answer)
    return status(answer, src.target)


def status(c, target):
    if c.status == "better":
        return "approve"
    if c.status in ("conflict", "unchecked"):
        return c.status
    return "hold" if c.upper < target else "unresolved"


def lookup(src, negative):
    # The sharp hand-derived lower bounds use A and the third outcome
    # to test G, or B and the third to test target - G.
    pair = src.sign[int(negative)]
    frame = int(np.prod(src.sign))
    s = []
    for bits in range(8):
        sign = pair * (1 - 2 * ((bits & 3).bit_count() & 1))
        z = frame * (1 - 2 * (bits >> 2))
        d = (sign - 1) / 2 - src.eta * sign * z
        if negative:
            d = (sign - 1) / 2 + src.eta * sign * z + src.target
        s.append(d)
    x = np.asarray(s)
    return np.maximum(0.0, 1 + x / (-x.min()))


def specialist(src, log, device, seed):
    choices = []
    for j in (0, 1):
        weights = lookup(src, bool(j))
        pilot = log.bits[PILOT * j : PILOT * (j + 1)] @ np.array([1, 2, 4])
        profit = weights[pilot]
        growth = float(np.log(profit).mean()) if profit.min() > 0 else -np.inf
        choices.append((growth, j, weights))
    best, j, weights = max(choices, key=lambda x: x[0])
    if best > 0:
        wealth = 0.0
        for _ in range(EARLY // CHUNK):
            counts = device.counts(src.axes[j], CHUNK)
            nonzero = counts > 0
            if min(weights[nonzero]) == 0:
                break
            wealth += float(counts[nonzero] @ np.log(weights[nonzero]))
            if wealth > np.log(4 / LEVEL) + 1e-10:
                return ("hold" if j else "approve"), False
    return fixed(src, device, level=LEVEL / 12, miss=0.075, seed=seed)


def trial(src, method, log):
    """No use of the population effect or held-out data in an acquisition."""
    device = Device(src, method)
    seed = 10 * src.seed + METHODS.index(method)
    mismatch = False
    if method == "fixed":
        verdict, mismatch = fixed(src, device, seed=seed)
    elif method == "specialist":
        verdict, mismatch = specialist(src, log, device, seed)
    else:
        lab, q = initial(src, log)
        case = lab.validation(q, gain=src.target, miss=0.075, early=EARLY, chunk=CHUNK, seed=seed)
        if method == "width":
            verdict = width(src, case, device, seed)
        else:
            case.run(device.acquire)
            outcome, proof = case.decision()
            lab.verify(proof)
            for action in case.proofs:
                lab.verify(action)
            verdict = {"better": "approve", "below_target": "hold"}.get(outcome, outcome)
        if lab.costs["additional"] != device.shots or lab.costs["queries"] != device.queries:
            raise ArithmeticError("Unpaid or missing device job")
    pilot = 0 if method == "fixed" else 2 * PILOT
    return dict(
        verdict=verdict,
        training=pilot + device.shots,
        bill=device.bill(),
        calls=device.queries + (0 if not pilot else 2) + 3,
        test_without_approval_interval=mismatch,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    if args.out.exists() or args.profile and args.profile.exists():
        raise FileExistsError("Use new output paths")
    records = []
    elapsed = Counter()
    for i in range(36):
        start = time.process_time()
        src = Source(i)
        log = src.pilot()
        elapsed["setup"] += time.process_time() - start
        methods = {}
        for method in METHODS:
            start = time.process_time()
            methods[method] = trial(src, method, log)
            elapsed[method] += time.process_time() - start
        start = time.process_time()
        audit = src.audit()
        elapsed["audit"] += time.process_time() - start
        records.append(
            dict(
                seed=src.seed,
                eta=src.eta,
                family=src.family,
                gain=src.truth,
                audit=round(audit, 12),
                methods=methods,
            )
        )
        print(i, src.family, [(r["training"], r["verdict"]) for r in methods.values()], flush=True)
    write(
        args.out,
        dict(
            format="blackout.decision/1",
            pilot=PILOT * 2,
            audit=AUDIT * 3,
            level=LEVEL,
            early=EARLY,
            chunk=CHUNK,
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
