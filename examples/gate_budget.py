"""Learn how much joint readout is necessary, then run a gate-limited test."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from blackout import Circuit, Lab, Update, verify_deployment
from blackout._io import write_text


def measure(job):
    """CPU-only source. The planner does not receive these probabilities."""
    rng = np.random.default_rng([888, job.index])
    d, m = 0.012, 0.05
    if job.index == 2:
        law = [(1 - m) / 2, (m - d) / 2, (m + d) / 2, (1 - m) / 2]
    else:
        mean = d if job.basis == (0, 0) else -d
        law = [(1 + mean) / 4, (1 - mean) / 4, (1 - mean) / 4, (1 + mean) / 4]
    counts = rng.multinomial(job.shots, law)
    return job.reply(
        {format(i, "02b"): int(k) for i, k in enumerate(counts) if k}, job=f"simulation-{job.index}"
    )


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    lab = Lab.empty(
        2,
        source="pair-on-cpu",
        provenance="simulation",
        anytime=True,
        batch=10000,
        budget=10036,
        calibration_shots=12,
    )
    swap = Update.between(lab.initial.source, Circuit(2), Circuit(2).h(0).h(1), {"Z0 Z1": -0.5})
    q = swap.select(lab, anchors=()).comparison
    plan = lab.joint(q, gain=0.01, disagreement=0.05, matched=True)
    budget = plan.gate_budget(copies=10000).refine(10)
    print("Simulation. Copy cap", budget.copies)
    print("CNOTs required at least", budget.floor, "sufficient", budget.sufficient)
    offer = budget.hybrid
    if budget.classify(6000) != "sufficient" or not offer or not offer.affordable:
        raise ArithmeticError("No certified instrument within these limits")
    budget.save(root / "budget.json")
    offer.save(root / "offer.json")
    cost = lab.verify(offer)
    print("Power lower bound", cost["power_lower"])
    lab.initial.save(root / "initial.npz")
    ticket = lab.start(offer, seed=91)
    lab.save(root / "waiting.json")
    for job in ticket.jobs:
        print(
            f"Job {job.index} uses {job.shots} copies and {job.calibration_shots} calibration attempts"
        )
        write_text(root / f"read-{job.index}.qasm", job.qasm())

    again = Lab.load(root / "waiting.json", lab.initial, expected=offer)
    reply = again.pending.collect(measure, directory=root / "receipts")
    decision = again.resume(reply)
    again.verify(decision)
    again.save(root / "study.json")
    decision.save(root / "decision.json")
    picked = swap.select(again, anchors=())
    folder = picked.export(root / "selection")
    verified = verify_deployment(folder, lab=again)
    print(
        "Selected", verified["selected"], "with", again.costs["total"], "attempts including calibration"
    )
    again.verify(budget)
    print("Test passed", again.verify(offer)["test_passed"])

    old = again.costs
    other = again.compare({"Y0 Y1": -1.0, "I": -0.75}, anchors=())
    other.save(root / "retasked.json")
    print("Is negative YY above .75?", again.verify(other)["decision"])
    if old != again.costs:
        raise ArithmeticError("Retasking should cost no additional measurements")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args().out)
