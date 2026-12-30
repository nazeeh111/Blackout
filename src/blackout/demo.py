"""A short offline workflow using pre-existing, disjoint IBM records."""

from __future__ import annotations

import math
from pathlib import Path

from ._io import write
from .datasets import bell, ibm, ibm_parities
from .lab import Lab
from .policy import CHSH, Policy, Task
from .session import Trainer
from .verify import check

DEMO_SOURCE = "fez-37-45-8dd900"


def replay(folder=None):
    """Replay exactly one recorded return, learn a new task and export."""
    root = Path(folder) if folder is not None else None
    if root:
        root.mkdir(parents=True, exist_ok=False)
    log = bell(DEMO_SOURCE)
    lab = Lab(log, alpha=0.05 / 256, budget=2048, batch=2048, allowed=((0, 0), (1, 1), (2, 2)))
    first = lab.policies()
    # Balanced alternative, using only the signs of the historical parities.
    z, y = log.moments(["Z0 Z1", "Y0 Y1"])
    a = math.copysign(1.0, z)
    b = -a * math.copysign(1.0, y)
    rival = Policy.rotations([0.0, math.pi / 2], [math.atan2(b, a), math.atan2(-b, a)])
    comparison = lab.policies(candidate=rival).comparison
    ticket = lab.ask(comparison)
    if ticket is None or ticket.basis != (0, 0):
        raise ArithmeticError("The planned basis is unavailable in this demo")
    plan = lab.forecast
    check(plan.dump())
    if root:
        log.save(root / "archive.json")
        lab.save(root / "pending.json")
        plan.save(root / "forecast.json")
        write(root / "request.json", ticket.dump())
        (root / "measure.qasm").write_text(ticket.qasm(), encoding="utf8")
        lab = Lab.load(root / "pending.json", log)
    # Only now access the matched XX block. This does not execute on a QPU.
    row = bell(DEMO_SOURCE, bases="XX").rows[0]
    receipt = ticket.reply_parity(row.plus, row.minus, job=row.job)
    finished = lab.resume(receipt)
    check(finished.dump())
    learned = lab.policies()
    weighted = lab.policies(Task([[4, 4, 1], [4, -4, 0], [0, 0, 60]]))
    local = Trainer(ibm("torino"), CHSH)
    for result in (learned, weighted):
        check(result.comparison.dump())
    check(local.dump())
    if root:
        write(root / "return.json", receipt)
        lab.save(root / "resumed.json")
        finished.save(root / "comparison.json")
        learned.export(root / "controllers")
        weighted.export(root / "retasked")
        local.save(root / "torino.json")
    summary = dict(
        kind="hardware archive replay",
        source=log.source,
        historical=log.cost,
        initial=first.status,
        before=[comparison.lower, comparison.upper],
        controls=plan.options,
        basis="XX",
        requested=ticket.shots,
        plan_gap=plan.gap,
        after=[finished.lower, finished.upper],
        policy=learned.status,
        classical=float(learned.classical),
        guaranteed_gain=learned.comparison.lower,
        second_task=weighted.status,
        second_gain=weighted.comparison.lower,
        classical_case=local.inspect().status,
        total_fez=lab.costs["total"],
        separate_torino=local.costs["total"],
        submitted=0,
        calibration="unreported",
        alpha_each=lab.alpha,
    )
    if root:
        write(root / "summary.json", summary)
    return summary


def decoder(device="fez", *, steps=160, bias_bound=0.0):
    """An unmeasured term cancels in the change of Bell decoder loss."""
    from .circuits import Circuit
    from .training import Update

    loss = {"I": -0.25, "Z0": 0.25, "Z1": 0.25, "Z0 Z1": -0.25}
    circuit = Circuit(2).ry(1, "alignment").cx(0, 1).h(0)
    train = Lab(ibm_parities(device, bias_bound=bias_bound))
    fit = train.fit(circuit, loss, [0.0], steps=steps)
    test = Lab(ibm_parities(device, "blocked_static", bias_bound=bias_bound))
    candidate = circuit.bound(fit.angles)
    evaluations = []
    for base in [0.0, math.pi / 4]:
        # Explicitly transport the two fixed circuits, never the evidence.
        frozen = Update.between(test.initial.source, circuit.bound([base]), candidate, loss)
        delta = frozen.for_source(test.initial.source, 2)
        if delta.coefficients[0, delta.words.index("Y0 Y1")] != 0:
            raise ArithmeticError("The missing YY target did not cancel")
        value = frozen.select(test)
        check(value.comparison.dump())
        evaluations.append(value)
    return fit, evaluations


def format_replay(d):
    def interval(x):
        return f"[{x[0] * 100:+.2f}, {x[1] * 100:+.2f}] pp"

    return "\n".join(
        [
            "BLACKOUT   /   OFFLINE REPLAY",
            f"IBM Fez   ·   {d['source']}   ·   {d['historical']:,} archived YY and ZZ shots",
            "",
            f"1  Hold the existing policy. The rival's gain is {interval(d['before'])}.",
            f"2  Choose {d['basis']} among {d['controls']} settings. Replay {d['requested']:,} reserved shots.",
            f"3  Resume. The rival's gain is now {interval(d['after'])}.",
            f"   The refitted controller clears the {d['classical']:.0%} classical limit by at least {d['guaranteed_gain'] * 100:.2f} pp.",
            f"4  Change the task. Lower bound on gain is {100 * d['second_gain']:+.2f} pp with zero further shots.",
            f"5  Separate IBM Torino log   ·   {d['separate_torino']:,} shots   ·   {d['classical_case']} policy suffices.",
            "",
            f"{d['total_fez']:,} Fez shots in total. Calibration cost was unreported. No device contacted.",
            "Gains are percentage points under the stated measurement model, projected from archived counts.",
        ]
    )
