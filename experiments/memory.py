"""Run the memory learner, controls, resource proof data and stress tests."""

from __future__ import annotations

import json
from math import cos, exp, pi, sin, sqrt
from pathlib import Path
from random import Random

from blackout.receiver import PRECISION, design, evaluate, fit, fixed_cap, guess_mass
from blackout.timegraph import uniform
from blackout.trials import HEADER, audit
from blackout.wiring import layout

FOLDER = Path("examples/memory")
SIMP = dict(
    availability=0.965,
    detector=0.988,
    late=0.004,
    readout=0.004,
    visibility=0.987,
    coherence_ns=11500,
    step_ns=100,
)
TEST_SEED = 38146


def device(slot, regime=0):
    """Trace-preserving loss model. Phase is a private simulator parameter."""
    c = SIMP.copy()
    if regime == 1:
        c.update(coherence_ns=1820, visibility=0.91)
    if regime == 2:
        c.update(visibility=0.0)
    a = slot * 0.73 + slot * slot * 0.004
    if regime == 3:
        a = -0.22 * slot * slot + 0.46
    v = c["visibility"] * exp(-slot * c["step_ns"] / c["coherence_ns"])
    if slot in (3, 7, 10, 11):
        v *= 0.72
    return c, a, v


def truth(slot, regime=0):
    c, a, v = device(slot, regime)
    present = c["availability"]
    detected = c["detector"] * (1 - c["late"])
    d = 1 - present + present * (1 - detected) ** 2
    amp = present * detected**2 * (1 - 2 * c["readout"]) ** 2 * v
    return dict(
        offset=d,
        tensor=[amp * cos(a), amp * sin(a), -amp * sin(a), amp * cos(a)],
        eligible=slot * 100 + 70 < 1850,
    )


def calibrate(seed=1942, shots=2048, regime=0):
    rng = Random(seed)
    records = []
    for slot in range(1, 25):
        values = truth(slot, regime)
        probes = []
        for corr in values["tensor"]:
            row = []
            for sign in (1, -1):
                probability = (1 + values["offset"] + sign * corr) / 2
                matches = sum(rng.random() < probability for _ in range(shots))
                row.extend([matches, shots])
            probes.append(row)
        records.append(dict(slot=slot, probes=probes))
    return dict(
        format="blackout.calibration/1",
        source="cpu-simulation",
        run=f"cpu-{seed}-{regime}",
        step_ns=100,
        deadline_ns=70,
        isolation_ns=1850,
        slots=records,
    )


def capture(plan, *, seed=TEST_SEED, regime=0, control="learned"):
    """Central sampler. No system in a real experiment can inspect both questions."""
    if control not in ("learned", "independent", "local", "uncompensated"):
        raise ValueError("unknown control")
    ask = Random(seed)
    instrument = Random(seed + 21877)

    def detect(bit, start):
        if instrument.random() >= c["detector"]:
            return 0, -1
        if instrument.random() < c["readout"]:
            bit = -bit
        timing = 90 if instrument.random() < c["late"] else 52
        return bit, start + timing

    for seq in range(1, plan["attempts"] + 1):
        j = ask.choice(plan["slots"])
        x, y = ask.randrange(2), ask.randrange(2)
        start = j * plan["step_ns"]
        if control == "local":
            yield seq, j, x, y, 1, 1, 1, 32, start + 32
            continue
        if control == "independent":
            # Perfect fixed supply with a single earliest-slot pair. If not
            # called then, Sol measures Z, retains the result and ignores y.
            A = x * pi / 2
            B = (1 - 2 * y) * pi / 4 if j == min(plan["slots"]) else 0
            a = instrument.choice((-1, 1))
            b = a if instrument.random() < (1 + cos(A - B)) / 2 else -a
            yield seq, j, x, y, 1, a, b, 32, start + 32
            continue
        c, phase, v = device(j, regime)
        if instrument.random() >= c["availability"]:
            yield seq, j, x, y, 0, 0, 0, -1, -1
            continue
        if control == "uncompensated":
            A = x * pi / 2
            B = (1 - 2 * y) * pi / 4
        else:
            A = plan["early"][x]
            B = plan["late"][str(j)][y]
        a = instrument.choice((-1, 1))
        b = a if instrument.random() < (1 + v * cos(A - B + phase)) / 2 else -a
        a, ta = detect(a, 0)
        b, tb = detect(b, start)
        yield seq, j, x, y, 1, a, b, ta, tb


def save(p, obj):
    p.write_text(json.dumps(obj, indent=2) + "\n")


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    data = calibrate()
    plan = design(data)
    save(FOLDER / "calibration.json", data)
    save(FOLDER / "plan.json", plan)
    outcomes = {}
    for mode in ("learned", "independent", "uncompensated", "local"):
        trials = list(capture(plan, control=mode))
        outcomes[mode] = audit(data, plan, trials, source="cpu-simulation")
        lines = [HEADER] + [",".join(map(str, row)) for row in trials]
        path = FOLDER / ("cpu.csv" if mode == "learned" else f"cpu-{mode}.csv")
        path.write_text("\n".join(lines) + "\n")
        o = outcomes[mode]
        print(mode, o["wins"], o["score"], o["conditional_test"], o["first_crossing"])
    fields = {j: truth(j) for j in range(1, 25)}
    true_score = evaluate(fields, plan["early"], plan["late"])
    equal = evaluate(fields, [0, pi / 2], {k: [pi / 4, -pi / 4] for k in plan["late"]})
    sweep = []
    for regime in (0, 1, 2, 3):
        other = calibrate(seed=9382, regime=regime)
        retrained = design(other)
        physical = {j: truth(j, regime) for j in range(1, 25)}
        sweep.append(
            dict(
                regime=regime,
                slots=retrained["slots"],
                decision=retrained["decision"],
                predicted=retrained["model_score"],
                frozen=evaluate(physical, plan["early"], plan["late"]),
                adapted=evaluate(physical, retrained["early"], retrained["late"]),
                cap=retrained["null_per_trillion"] / PRECISION,
            )
        )
    summary = dict(
        format="blackout.memory/1",
        simulation=SIMP,
        seed=TEST_SEED,
        candidate_slots=len(data["slots"]),
        allowed=sum(v["eligible"] for v in fit(data).values()),
        chosen=plan["slots"],
        true_score=true_score,
        uncompensated=equal,
        predicted=plan["model_score"],
        ceiling_gap=plan["model_optimality_gap"],
        planned_attempts=plan["attempts"],
        audits=outcomes,
        transfer=sweep,
        clocks=[
            dict(
                beats=k,
                guess=str(guess_mass(uniform(k))),
                cap=fixed_cap(k - 1) / PRECISION,
                necessary_contrast=(1 + (sqrt(2) - 1) / (k - 1)) / sqrt(2),
            )
            for k in (2, 3, 4, 8, 16, 32, 64)
        ],
        wiring=[dict(links=m, shape=layout(16, m)) for m in range(241)],
    )
    save(Path("results/memory.json"), summary)
    print(
        "slots",
        plan["slots"],
        "prediction",
        plan["model_score"],
        "true",
        true_score,
        "margin relaxation",
        plan["model_optimality_gap"],
        "cap",
        plan["null_per_trillion"] / PRECISION,
    )
    print("regimes", [(x["decision"], x["frozen"], x["adapted"]) for x in sweep])


if __name__ == "__main__":
    main()
