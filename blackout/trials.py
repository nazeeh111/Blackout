"""Chronological comparison against fresh independent quantum supplies.

The witness is conditional on a physical acquisition protocol. A file by
itself is neither an authenticated log nor evidence of isolated operation.
"""

from __future__ import annotations

import csv
from collections import Counter
from math import log, sqrt

from .receiver import DELTA, PRECISION, fingerprint, validate

HEADER = "seq,slot,x,y,herald,a,b,a_ns,b_ns"
UNIT = 10**24
CAP = UNIT * 10**30


def csv_rows(stream):
    rows = csv.reader(stream, strict=True)
    if next(rows, None) != HEADER.split(","):
        raise ValueError("unexpected timing ledger header")
    for row in rows:
        if len(row) != 9 or any(not s.isascii() or len(s) > 19 or not s for s in row):
            raise ValueError("expected nine bounded integers per attempt")
        values = tuple(int(t) for t in row)
        if any(str(a) != b for a, b in zip(values, row)):
            raise ValueError("use canonical decimal integers in the timing ledger")
        yield values


def audit(data, plan, rows, *, source="external-unverified"):
    validate(plan, data)
    if source not in ("cpu-simulation", "external-unverified"):
        raise ValueError("unknown ledger provenance")
    allowed = set(plan["slots"])
    null = plan["null_per_trillion"]
    bet = plan["bet_per_trillion"]
    wealth = peak = UNIT
    first = None
    total = wins = empty = late = lost = 0
    freq = Counter()
    repeats = 0
    previous = None
    for row in rows:
        if len(row) != 9 or any(type(t) is not int for t in row):
            raise ValueError("timing ledger rows must be nine integers")
        n, slot, x, y, herald, a, b, ta, tb = row
        if n != total + 1 or n > plan["attempts"] or slot not in allowed:
            raise ValueError("missing, extra, out-of-order or unscheduled attempt")
        if x not in (0, 1) or y not in (0, 1) or herald not in (0, 1):
            raise ValueError("use bit-valued inputs and herald")
        if not herald and (a or b):
            raise ValueError("unavailable pairs require the agreed local fallback")
        empty += 1 - herald
        outputs = []
        for value, t, start in [(a, ta, 0), (b, tb, slot * plan["step_ns"])]:
            if value == 0:
                if t != -1:
                    raise ValueError("missing output must carry time -1")
                lost += herald
                outputs.append(1)
            elif value not in (-1, 1) or t < start:
                raise ValueError("early response or unknown outcome")
            elif t > start + plan["deadline_ns"]:
                late += 1
                outputs.append(1)
            else:
                outputs.append(value)
        won = outputs[0] * outputs[1] == (-1 if x * y else 1)
        total += 1
        wins += int(won)
        cell = (slot, x, y)
        freq[cell] += 1
        repeats += int(cell == previous)
        previous = cell
        # Floor every update, cap above. Both choices reduce the process.
        # Optional monitoring does not require an IID outcome law.
        if won:
            wealth = min(CAP, wealth * bet // null)
        else:
            wealth = wealth * (PRECISION - bet) // (PRECISION - null)
        peak = max(wealth, peak)
        if wealth >= plan["sequential_threshold"] * UNIT and first is None:
            first = n
    if total != plan["attempts"]:
        raise ValueError("incomplete run, include every attempted trial")
    cells = len(allowed) * 4
    warnings = []
    # Under the scheduled law, counts and adjacent repeats have Binomial
    # marginals. These coarse checks cannot establish setting independence.
    expected = 1 / cells
    tol = sqrt(log(2 * (cells + 1) / 1e-6) / (2 * total))
    counts = list(freq.values()) + ([0] if len(freq) < cells else [])
    if any(abs(n / total - expected) > tol for n in counts):
        warnings.append("input frequency inconsistency")
    if total > 1 and abs(repeats / (total - 1) - expected) > sqrt(
        log(2 * (cells + 1) / 1e-6) / (2 * (total - 1))
    ):
        warnings.append("unexpected adjacent repetitions")
    if total >= cells * 10 and len(freq) != cells:
        warnings.append("missing setting combinations")
    # Fixed final length. Hoeffding-Azuma for bounded martingale differences
    # bounds the average conditional win probability, even under adaptation.
    lower = max(0.0, wins / total - sqrt(log(200) / (2 * total)))
    excess = max(0.0, lower - null / PRECISION)
    from .windows import minimum_lookback

    return dict(
        format="blackout.memory-audit/1",
        lookback=None if warnings else minimum_lookback(plan, wins),
        final_mean_lower=lower,
        additive_tolerance=excess,
        minimum_unrestricted_fraction=excess / (1 - null / PRECISION),
        minimum_clock_guess=max(0.0, (lower - 0.75) / DELTA),
        source=source,
        plan_sha256=fingerprint(plan),
        attempts=total,
        wins=wins,
        score=wins / total,
        unavailable=empty,
        missing_detector_outputs=lost,
        late_outputs=late,
        recurring_inputs=repeats,
        observed_cells=len(freq),
        expected_cells=cells,
        independent_supply_cap=null / PRECISION,
        peak_e=peak / UNIT,
        final_e=wealth / UNIT,
        first_crossing=first,
        input_warnings=warnings,
        conditional_test=(
            "check-inputs" if warnings else "crossed" if first is not None else "inconclusive"
        ),
        physical_evidence_verified=False,
    )
