"""Measure CPU time of a complete two-setting decision, with a scalar reference.

Run each variant in a fresh process. Outcomes are synthetic, with fixed sign
frequencies rounded to each actual job size. This measures software costs.
"""

import argparse
import json
import resource
import sys
import time
from contextlib import ExitStack
from fractions import Fraction
from statistics import median
from unittest.mock import patch

from blackout import Circuit, Lab, Update, trial
from blackout._binomial import Mass


def bisection(n, successes, coin, alpha):
    """Reference inversion. Check the same binomial upper tail at every midpoint."""
    if not successes:
        return 0.0
    lo, hi = 0.0, 1.0
    level = Fraction(alpha)
    for _ in range(48):
        p = (lo + hi) / 2
        if Mass(n, p).tail(successes, coin + 1) <= level:
            lo = p
        else:
            hi = p
    return lo


def run(favorable):
    def acquire(job):
        if job.basis not in ((0, 0), (2, 2)) or "measure q -> c;" not in job.qasm():
            raise ValueError("Unexpected readout")
        even = round(job.shots * (0.52 if (job.basis[0] == 0) == favorable else 0.48))
        return job.reply({"00": even, "01": job.shots - even}, job=f"cpu-{job.index}")

    start = time.process_time()
    lab = Lab.empty(
        2,
        source="cpu-bench",
        provenance="simulation",
        anytime=True,
        budget=130000,
        batch=130000,
        calibration_shots=16,
    )
    swap = Update.between("cpu-bench", Circuit(2), Circuit(2).h(0).h(1), {"Z0 Z1": -0.5})
    question = swap.select(lab, anchors=()).comparison
    offer = lab.power(question, gain=0.01, reuse=False)
    planned = time.process_time()
    # Exercise the same system randomness as an unseeded lab. No backend is contacted.
    ticket = lab.start(offer)
    assigned = time.process_time()
    restored = Lab.from_dict(lab.dump(), lab.initial, expected=ticket.token)
    result = restored.resume(restored.pending.collect(acquire))
    report = restored.verify(offer)
    outcome = restored.verify(result)["decision"]
    change = swap.select(restored, anchors=())
    end = time.process_time()
    if (
        report["execution"] != "completed"
        or outcome != ("better" if favorable else "worse")
        or change.accepted != favorable
        or restored.costs["measurements"] != 124109
        or restored.costs["total"] != 124141
    ):
        raise ArithmeticError("Operating point changed")
    return dict(
        decision=outcome,
        shots=restored.costs["measurements"],
        calibration=restored.costs["calibration"],
        jobs=len(ticket.jobs),
        planning=planned - start,
        assigning=assigned - planned,
        completing=end - assigned,
        total=end - start,
    )


def profile(scalar):
    with ExitStack() as scope:
        if scalar:
            scope.enter_context(patch.object(trial, "confidence", bisection))
            draw = trial._allocation

            def scalar_draw(rng, ends, shots, *, serial=False):
                return draw(rng, ends, shots, serial=True)

            scope.enter_context(patch.object(trial, "_allocation", scalar_draw))
        rows = [run(i % 2 == 0) for i in range(6)]
    return dict(
        format="blackout.readout-timing/1",
        variant="scalar" if scalar else "default",
        synthetic=True,
        submitted=0,
        trials=rows,
        cpu_seconds=sum(r["total"] for r in rows),
        warm_median_seconds=median(r["total"] for r in rows[1:]),
        peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scalar", action="store_true", help="Draw one setting at a time and use 48 bisections"
    )
    print(json.dumps(profile(parser.parse_args().scalar), indent=2))
