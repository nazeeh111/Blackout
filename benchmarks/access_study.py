"""CPU comparison specified in access_protocol.md. No implicit I/O on import."""

from __future__ import annotations

import argparse
import hashlib
import math
import resource
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

import blackout
from blackout import Lab
from blackout._betting import _lower as bet
from blackout._confidence import _lower as binomial
from blackout._io import read, write
from blackout.access import AccessDecision, ClassicalCode, _cap, _costs
from blackout.audit import check
from blackout.memory import MemorySource

PILOT = 1024
CAP = 12288
JOB = 128
AUDIT = 1024
TASKS = (0.50, 0.03, 0.97)
METHODS = (
    "replay",
    "refined",
    "split",
    "pauli",
    "grouped",
    "rotated",
    "rotated_y",
    "restart",
    "restart_y",
    "refit",
)
SEED = 790100
HEAD = 256


def source(i, start_seed=SEED):
    family = "planar" if i < 24 else "rotated" if i < 36 else "weak" if i < 42 else "biased"
    probs = {"rotated": (0.275, 0.225, 0.24, 0.26), "biased": (0.45, 0.05, 0.05, 0.45)}
    return family, MemorySource(
        sensors=8 * (1 + i % 2),
        seed=start_seed + i,
        visibility={"weak": 0.1, "biased": 0.55}.get(family, 0.995),
        imbalance=0.04 if i % 4 < 2 else -0.04,
        inversion=0.002,
        phase=0 if family == "planar" else math.pi / 2,
        probabilities=probs.get(family, (0.25,) * 4),
    )


def directions(fit):
    t, p = np.asarray(fit.angles), np.asarray(fit.azimuths)
    return np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=-1)


def draw(cpu, axes, n, rng):
    """The only data channel available to the dedicated methods."""
    k = rng.choice(4, size=n, p=cpu.probabilities)
    labels = 1 - 2 * cpu.labels[k]
    signs = np.where(rng.random((n, 1)) < cpu.inversion, -1, 1)
    mean = signs * np.sum(cpu.vectors[k] * axes, axis=2)
    y = 2 * (rng.random(mean.shape) < 0.5 + 0.5 * mean) - 1
    return labels, y


def evaluate(cpu, axes, decision):
    """Scoring only. Never called during acquisition."""
    probs = cpu.probabilities
    labels = 1 - 2 * cpu.labels
    bias = labels.T @ probs
    corrs = np.einsum("ki,k,kab->iab", labels, probs, cpu.vectors) * (1 - 2 * cpu.inversion)
    linear = np.sum(corrs * axes, axis=-1).mean(axis=1)
    radius = np.maximum(abs(bias)[:, None], np.linalg.norm(corrs, axis=-1)).mean(axis=1)
    p = decision.first

    def score(v):
        return float(0.5 + 0.5 * (p * v[0] + (1 - p) * v[1]))

    oracle = score(radius)
    trained = score(linear)
    rule = decision.code
    pay = 0.0
    for row, prob in zip(cpu.labels, probs, strict=True):
        payload = rule.encode(*map(int, row))
        for j, w in enumerate((p, 1 - p)):
            for coin in (0, 1):
                pay += 0.5 * w * prob * (rule.decode(payload, j, coin=coin) == row[j])
    # Enumerate all four possible reconstructions for either message.
    h = (cpu.labels[:, None, :] != cpu.labels[None, :, :]) @ np.array([p, 1 - p])
    classical = 1.0 - max(0.0, min(float(probs @ np.minimum(a, b)) for a in h.T for b in h.T))
    lower, upper = decision.trained
    left, right = decision.classical
    misses = (
        trained < lower - 1e-9
        or trained > upper + 1e-9
        or classical < left - 1e-9
        or classical > right + 1e-9
        or pay < left - 1e-9
        or decision.best_qubit_upper < oracle - 1e-9
    )
    wrong = (
        decision.status == "qubit"
        and trained <= classical
        or decision.status == "classical"
        and pay < oracle - 1e-10
    )
    return dict(
        **asdict(decision),
        population=trained,
        optimal_qubit=oracle,
        optimal_bit=classical,
        bit=float(pay),
        miscovered=bool(misses),
        wrong=bool(wrong),
    )


def interval(n, value, delta):
    if not n:
        return (-1.0, 1.0)
    p = (n + value) / (2 * n)
    rate = (math.log(4 / delta) + 0.5 * math.log(n)) / n
    return (2 * binomial(p, rate) - 1, 1 - 2 * binomial(1 - p, rate))


class Measurements:
    """Simultaneous word bounds specialized to the two known tasks."""

    def __init__(self, bits, bases):
        m = bits.shape[1] - 2
        self.n = 0
        self.labels = np.zeros(3)
        self.count = np.zeros((m, 3))
        self.sums = np.zeros((2, m, 3))
        self.add(1 - 2 * bits[:, :2], 1 - 2 * bits[:, 2:], bases[:, 2:])

    def add(self, labels, signals=None, axis=None):
        self.n += len(labels)
        self.labels[:2] += labels.sum(axis=0)
        self.labels[2] += (labels[:, 0] * labels[:, 1]).sum()
        if signals is not None:
            for k in range(3):
                visible = np.broadcast_to(axis, signals.shape) == k
                self.count[:, k] += visible.sum(axis=0)
                self.sums[:, :, k] += labels.astype(float).T @ (visible * signals)

    def summaries(self, alpha, *, empirical):
        # Half the word allocation on three input moments. Half on
        # all possible single-sensor correlation components.
        bias = np.array([interval(self.n, v, alpha / 6) for v in self.labels])
        box = np.array(
            [
                interval(int(n), v, alpha / (2 * self.sums.size))
                for q in self.sums
                for n, v in zip(self.count.flat, q.flat, strict=True)
            ]
        ).reshape(*self.sums.shape, 2)
        lo, hi = box[..., 0], box[..., 1]
        means = self.sums / np.maximum(1, self.count)
        v = means if empirical else np.clip(0.0, lo, hi)
        v = np.where(np.linalg.norm(v, axis=-1, keepdims=True) > 0, v, means)
        v = np.where(np.linalg.norm(v, axis=-1, keepdims=True) > 0, v, [0.0, 0.0, 1.0])
        axes = v / np.linalg.norm(v, axis=-1, keepdims=True)
        a = np.min(axes[..., None] * box, axis=-1).sum(-1).mean(-1)
        b = np.max(axes[..., None] * box, axis=-1).sum(-1).mean(-1)
        norms = np.linalg.norm(abs(box).max(-1), axis=-1)
        upper = np.minimum(1.0, np.maximum(abs(bias[:2]).max(-1)[:, None], norms)).mean(-1)
        return bias, axes, 0.5 + 0.5 * a, 0.5 + 0.5 * b, 0.5 + 0.5 * upper


def decide(tasks, bias, low, high, upper):
    weak = np.maximum(0.0, np.maximum(bias[:, 0], -bias[:, 1]))
    strong = abs(bias).max(axis=1)
    caps = np.minimum(upper, _cap(low, max(strong)))
    answers = []
    for t in tasks:
        weights = np.array([t, 1.0 - t])
        a, b = float(weights @ low), float(weights @ high)
        maximum = float(weights @ caps)
        costs = _costs(t, weak)
        j = int(np.argmin(costs))
        cl, cu = 1 - min(costs), 1 - min(_costs(t, strong))
        code = ClassicalCode(
            int(t < 0.5) if j == 2 else 1 - j, j == 2, None if weak[j] == 0 else int(bias[j, 1] < 0)
        )
        status = "qubit" if a > cu + 1e-12 else "classical" if maximum < cl - 1e-12 else "unresolved"
        answers.append(
            AccessDecision(t, status, (a, min(b, maximum)), (float(cl), float(cu)), maximum, code)
        )
    return answers


def adaptive(cpu, pilot, method):
    options = dict(budget=CAP, batch=2048, max_rank=2, anytime=True)
    if method in ("replay", "refined"):
        lab = Lab.replay(
            pilot, pilot=HEAD, select=lambda p: p.random_access(method="empirical"), **options
        )
    else:
        lab = Lab(pilot, **options)
    # Precompute no answers. Coupling by call index makes streams
    # insensitive to incidental serialization or job identifier changes.
    jobs = {}

    def acquire(job):
        if job.token not in jobs:
            rng = np.random.default_rng([cpu.seed, 2, len(jobs)])
            bases = np.broadcast_to(np.asarray(job.basis), (job.shots, cpu.wires))
            bits = cpu._draw(bases, rng)
            counts = Counter("".join(map(str, row[::-1])) for row in bits)
            jobs[job.token] = job.reply(dict(counts), job="simulation-" + job.token)
        return jobs[job.token]

    def settled(prefix):
        new = lab._preview(prefix).random_access()
        return new.decide(d.first).status != "unresolved"

    while True:
        fit = lab.random_access()
        decisions = [fit.decide(t) for t in TASKS]
        if lab.costs["remaining"] < 1 or all(d.status != "unresolved" for d in decisions):
            break
        for d in decisions:
            if d.status == "unresolved" and (target := fit.next_comparison(lab, d.first)):
                packet = lab.ask(target)
                check(lab.forecast.dump())
                receipt = packet.collect(acquire, chunk=JOB, width=0.0, stop=settled)
                lab.resume(receipt)
                break
        else:
            break
    if method == "refined":
        fit = fit.refine(lab, preserve=TASKS)
        decisions = [fit.decide(t) for t in TASKS]
    for t in TASKS:
        check(fit.dump(t))
    if len(jobs) != lab.costs["queries"]:
        raise ValueError("Query count mismatch")
    return directions(fit), decisions, lab.costs["total"], 1 + lab.costs["queries"]


def score_interval(values, failure, radius):
    # Time-uniform betting only. Both queries share the same measured shots
    # for the grouped comparator.
    x, n = np.unique(0.5 + 0.5 * np.asarray(values) / radius, return_counts=True)
    return 0.5 + radius * (bet(x, n, 2 / failure) - 0.5), 0.5 + radius * (
        0.5 - bet(1 - x, n, 2 / failure)
    )


def alternative(cpu, pilot, method, tasks=TASKS, *, instance=0, alpha=0.05):
    rng = np.random.default_rng([cpu.seed, 3, instance])
    m = cpu.wires - 2
    if instance:
        bases = 2 * rng.integers(0, 2, (PILOT, m + 2))
        bases[:, :2] = 2
        data = Measurements(cpu._draw(bases, rng), bases)
    else:
        data = Measurements(pilot.bits, pilot.bases)
    paid = PILOT
    calls = 1
    if method == "pauli":
        while True:
            bias, axes, lo, hi, cap = data.summaries(alpha, empirical=False)
            report = decide(tasks, bias, np.maximum(0.0, lo), np.minimum(1.0, hi), cap)
            if paid >= PILOT + CAP or all(x.status != "unresolved" for x in report):
                return axes, report, paid, calls
            mode = np.broadcast_to((np.arange(1024) % 3)[:, None], (1024, m))
            y, b = draw(cpu, np.eye(3)[mode], 1024, rng)
            data.add(y, b, mode)
            calls += 1
            paid += 1024
    score_failure = alpha / 4
    if method == "split":
        # A dedicated strategy knows the random X/Z inclusion law.
        # Freeze the readouts on the first HEAD attempts only.
        first = Measurements(pilot.bits[:HEAD], pilot.bases[:HEAD])
        _, axes, _, _, _ = first.summaries(alpha / 2, empirical=True)
        signs = 1 - 2 * pilot.bits[HEAD:]
        axis = pilot.bases[HEAD:, 2:]
        bounds = []
        for j in range(2):
            factors = axes[j, np.arange(m), axis]
            values = 2 * signs[:, j] * (factors * signs[:, 2:]).mean(axis=1)
            bounds.append(score_interval(values, alpha / 8, 2.0))
        lo, hi = np.asarray(bounds).T
        bias, _, _, _, cap = data.summaries(alpha / 2, empirical=True)
        report = decide(tasks, bias, np.maximum(0.0, lo), np.minimum(1.0, hi), cap)
        if all(x.status != "unresolved" for x in report):
            return axes, report, paid, calls
        score_failure = alpha / 8
        method = "grouped"
    if method in ("rotated_y", "grouped"):
        y, x = draw(cpu, np.array([0.0, 1.0, 0.0])[None, None], 512, rng)
        data.add(y, x, 1)
        paid += 512
        calls += 1
    bias, axes, _, _, cap = data.summaries(alpha / 2, empirical=True)
    grouped = method == "grouped"
    values = [[], []]
    radius = np.sum(abs(axes), axis=2).mean(axis=1) if grouped else [1.0, 1.0]
    while paid + JOB * (3 if grouped else 2) <= PILOT + CAP:
        if grouped:
            raw = np.zeros((2, JOB))
            for k in range(3):
                y, x = draw(cpu, np.eye(3)[k][None, None], JOB, rng)
                data.add(y, x, k)
                raw += y.T * (axes[:, :, k] @ x.T) / m
            for j in range(2):
                values[j].extend(raw[j])
            calls += 3
            paid += 3 * JOB
        else:
            for j in range(2):
                y, x = draw(cpu, axes[j][None], JOB, rng)
                data.add(y)
                values[j].extend(y[:, j] * x.mean(axis=1))
                calls += 1
                paid += JOB
        bias, _, _, _, cap = data.summaries(alpha / 2, empirical=True)
        interval = [score_interval(v, score_failure, r) for v, r in zip(values, radius, strict=True)]
        lo, hi = np.asarray(interval).T
        report = decide(tasks, bias, np.maximum(0.0, lo), np.minimum(1.0, hi), cap)
        if all(x.status != "unresolved" for x in report):
            break
    return axes, report, paid, calls


def trial(cpu, pilot, method):
    if method in ("replay", "refined", "refit"):
        axes, answers, shots, calls = adaptive(cpu, pilot, method)
        fits = [axes] * len(TASKS)
    elif method in ("restart", "restart_y"):
        runs = [
            alternative(
                cpu,
                pilot,
                method.replace("restart", "rotated"),
                (t,),
                instance=k + 1,
                alpha=0.05 / len(TASKS),
            )
            for k, t in enumerate(TASKS)
        ]
        axes = runs[0][0]
        answers = [row[1][0] for row in runs]
        fits = [row[0] for row in runs]
        shots = sum(row[2] for row in runs)
        calls = sum(row[3] for row in runs)
    else:
        axes, answers, shots, calls = alternative(cpu, pilot, method)
        fits = [axes] * len(TASKS)
    rng = np.random.default_rng([cpu.seed, 4])
    hits = 0
    for j, layer in enumerate(axes):
        labels, signals = draw(cpu, layer[None], AUDIT, rng)
        hits += int(np.sum(labels[:, j, None] == signals))
    return dict(
        training=shots,
        calls=calls + 2,
        audit_hits=hits,
        decisions=[evaluate(cpu, q, d) for q, d in zip(fits, answers, strict=True)],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=48)
    args = parser.parse_args()
    if args.start < 0 or args.count < 1 or args.start + args.count > 48:
        parser.error("Choose a subset of the 48 protocol sources")
    if args.out.exists() or args.profile and args.profile.exists():
        raise FileExistsError("Choose a new output")
    args.work.mkdir(exist_ok=True, parents=True)
    files = [Path(__file__), *sorted(Path(blackout.__file__).parent.glob("*.py"))]
    stamps = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    context = dict(files=stamps, numpy=np.__version__, python=sys.version.split()[0])
    manifest = args.work / "context.json"
    if not manifest.exists():
        if any(args.work.iterdir()):
            raise ValueError("Use a new work directory")
        write(manifest, context)
    elif read(manifest) != context:
        raise ValueError("Runtime or source changed. Use a new work directory.")
    records = []
    consumed = Counter()
    for i in range(args.start, args.start + args.count):
        name, cpu = source(i)
        pilot = cpu.archive(PILOT)
        row = dict(family=name, seed=cpu.seed, sensors=cpu.wires - 2, methods={})
        for method in METHODS:
            f = args.work / f"{i}-{method}.json"
            if not f.exists():
                start = time.process_time()
                result = trial(cpu, pilot, method)
                cost = time.process_time() - start
                write(f, dict(source=cpu.source, method=method, result=result, cpu_seconds=cost))
            receipt = read(f)
            if (receipt["source"], receipt["method"]) != (cpu.source, method):
                raise ValueError("Changed source or method")
            consumed[method] += receipt["cpu_seconds"]
            row["methods"][method] = receipt["result"]
        print(
            i,
            name,
            [
                (t["training"], "".join(d["status"][0] for d in t["decisions"]))
                for t in row["methods"].values()
            ],
            flush=True,
        )
        records.append(row)
    write(
        args.out,
        dict(
            format="blackout.access-study/2",
            pilot=PILOT,
            extra_cap=CAP,
            audit_per_label=AUDIT,
            probabilities=list(TASKS),
            records=records,
        ),
    )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    profile = dict(
        cpu_seconds=dict(consumed), peak_bytes=peak * (1 if sys.platform == "darwin" else 1024)
    )
    print(profile)
    if args.profile:
        write(args.profile, profile)


if __name__ == "__main__":
    main()
