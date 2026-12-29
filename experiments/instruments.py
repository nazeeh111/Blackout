"""Translate the four QPU schedules into reusable XOR instrument models."""

import json
from fractions import Fraction as F
from math import sqrt
from pathlib import Path

from blackout.instrument import balanced_interval, compile_instrument, inspect, score

GAME = [[4, 4, 1], [4, -4, 0], [0, 0, 60]]


def instruments(source):
    schedules = {}
    for key, s in source["series"].items():
        rows = s["equal_by_repeat_and_setting"]
        if len(rows) != 6 or any(len(r) != 4 or any(not 0 <= v <= 1024 for v in r) for r in rows):
            raise ValueError("wrong number of bins")
        data = dict(
            format="blackout.instrument/1",
            total=[6144] * 4,
            same=list(map(sum, zip(*rows))),
            invert=True,
        )
        frame = inspect(data)
        interval = balanced_interval(data)
        p = F(frame["best_score"])
        schedules[key] = dict(
            data=data,
            frame=frame,
            interval=interval,
            physical_forecast_test=False,
            forecast_projection=str(F(3, 5) + F(2, 5) * p),
            implied_bonus_ratio=float(4 * p - 3) / (sqrt(2) - 1),
            clock_crossover=next((n for n in range(1, 65) if 0.75 + (sqrt(2) - 1) / (4 * n) < p), None),
        )
    return schedules


def main():
    source = json.loads(Path("data/ibm.json").read_text())
    schedules = instruments(source)
    chosen = {}
    for name, r in schedules.items():
        print(
            name,
            r["frame"]["local"],
            r["frame"]["maximum_chsh"],
            float(F(r["forecast_projection"])),
            r["interval"],
            flush=True,
        )
    for d in ("fez", "torino"):
        training = schedules[d + "_roundrobin"]["data"]
        held = schedules[d + "_blocked_static"]["data"]
        compiled = compile_instrument(GAME, training)
        actual = score(GAME, held, compiled["controllers"])
        chosen[d] = dict(program=compiled, evaluation=held, fixed_plan_projection=str(actual))
        print(d, compiled["local"], float(F(compiled["projected"])), float(actual))
    out = dict(
        total=98304,
        series=schedules,
        transfer=chosen,
        source="public QPU shot aggregates. No new run. Timing only projected.",
    )
    Path("results/instruments.json").write_text(json.dumps(out, indent=2) + "\n")
    Path("examples/instrument.json").write_text(
        json.dumps(schedules["fez_roundrobin"]["data"], indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
