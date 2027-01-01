"""Can one joint controller handle a changing unknown disagreement rate?"""

from __future__ import annotations

import argparse
import math
import resource
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.joint_limits import ALPHA, AUDIT, GAIN, MISS, early_local, local_draw
from blackout import Circuit, Lab, Update
from blackout._io import write

START = 966000
SIZE = 512
RATES = (0.01, 0.05, 0.25, 1.0)


def law(d, m):
    return [(1 - m) / 2, (m - d) / 2, (m + d) / 2, (1 - m) / 2]


def oracle(rng, d, m):
    """Privileged knowledge of the true rate under the two point hypotheses."""
    growth = math.log1p(GAIN / m)
    drop = math.log1p(-GAIN / m) if m > GAIN else -math.inf
    wealth = 0.0
    probs = law(d, m)
    for i in range(1952):
        _, down, up, _ = rng.multinomial(SIZE, probs)
        wealth += up * growth + (down * drop if down else 0)
        if wealth >= -math.log(ALPHA) or wealth <= math.log(MISS):
            passed = bool(wealth >= -math.log(ALPHA))
            return dict(
                training=(i + 1) * SIZE,
                calls=i + 3,
                selected=passed,
                test=passed,
                status="approve" if passed else "hold",
            )
    return dict(training=1952 * SIZE, calls=1954, test=False, selected=False, status="unresolved")


def proposal():
    lab = Lab.empty(
        2, source="two-axes", provenance="simulation", anytime=True, batch=1000000, budget=1000000
    )
    model = Update.between("two-axes", Circuit(2), Circuit(2).h(0).h(1), {"Z0 Z1": -0.5})
    q = model.select(lab, anchors=()).comparison
    offer = lab.joint(q, gain=GAIN, adaptive=True)
    if not offer.affordable or offer.condition != "unrestricted":
        raise ValueError("Adaptive study requires an unrestricted design")
    return lab, model, offer


def adaptive(rng, d, m):
    lab, model, offer = proposal()
    ticket = lab.start(offer)
    if ticket.circuit().serialize()["ops"] != [["cx", 0, 1], ["h", 0]]:
        raise ValueError("Wrong Bell analyzer")
    probs = law(d, m)

    def collect(job):
        counts = rng.multinomial(job.shots, probs)
        return job.reply({format(i, "02b"): int(v) for i, v in enumerate(counts) if v}, job=job.token)

    lab.resume(ticket.collect(collect, chunk=SIZE))
    final = model.select(lab, anchors=())
    lab.verify(final.comparison)
    outcome = lab.verify(offer)
    result = final.comparison.status
    if result == "unresolved" and final.comparison.upper < GAIN:
        result = "below_target"
    return dict(
        training=lab.costs["measurements"],
        calls=2 + lab.costs["queries"],
        status=result,
        selected=final.accepted,
        test=outcome["test_passed"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", type=Path)
    args = p.parse_args()
    if args.out.exists() or args.profile and args.profile.exists():
        p.error("Choose new outputs")
    records = []
    elapsed = Counter()
    for i in range(256):
        seed = START + i
        m = RATES[i // 64]
        d = GAIN if i % 64 < 32 else 0.0
        methods = {}
        for name, rule in (("adaptive", adaptive), ("informed", oracle), ("local", None)):
            start = time.process_time()
            rng = np.random.default_rng([seed, 0 if rule else 1])
            methods[name] = rule(rng, d, m) if rule else early_local(d, rng)
            elapsed[name] += time.process_time() - start
        start = time.process_time()
        rng = np.random.default_rng([seed, 2])
        score = 0
        for axis, sign in ((0, 1), (2, -1)):
            a, b, c, e = local_draw((axis, axis), AUDIT // 2, rng, d)
            score += sign * int(a + e - b - c)
        elapsed["audit"] += time.process_time() - start
        records.append(dict(seed=seed, gain=d, mismatch=m, audit=score / AUDIT, methods=methods))
        print(
            i,
            d,
            m,
            [row["training"] for row in methods.values()],
            [row["status"] for row in methods.values()],
            flush=True,
        )
    lab, _, offer = proposal()
    lab.verify(offer)
    write(
        args.out,
        dict(
            format="blackout.adaptive-study/1",
            alpha=ALPHA,
            miss=MISS,
            audit_shots=AUDIT,
            records=records,
            plan=offer.dump(),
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
