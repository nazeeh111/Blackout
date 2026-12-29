"""After training, test one frozen timing policy on untouched IID signed counts.

The bound is for the population of questions. The success probabilities are
computed from a physical model, not observations of a quantum machine.
"""

from math import isfinite, log, sqrt

from .contrarian import expected
from .game import classical, matrix


def check(program):
    tables = program["policy"]
    times = program["times"]
    if len(tables) != 2 or len(times) != 2:
        raise ValueError("two local programs required")
    for choices, rules in zip(times, tables):
        if (
            len(choices) != 3
            or len(rules) != 9
            or any(type(x) is not int or x not in (0, 1) for x in choices)
        ):
            raise ValueError("invalid clock table")
        for i, entry in enumerate(rules):
            if int(i % 3 != 0) != choices[i // 3]:
                if type(entry) is not int or abs(entry) != 1:
                    raise ValueError("unmeasured output must be a fixed bit")
            else:
                if (
                    type(entry) is not list
                    or len(entry) != 3
                    or any(type(x) is not int or abs(x) > 10**30 for x in entry)
                ):
                    raise ValueError("expected axis")
                x, y, d = entry
                if d <= 0 or x * x + y * y != d * d:
                    raise ValueError("nonphysical setting")


def test_policy(program, observations, *, total, alpha=0.05, visibility="1", price="0"):
    """Require the raw trial total. A single cell must have a fixed parity label."""
    check(program)
    h = matrix(observations)
    if len(h) != 9 or len(h[0]) != 9:
        raise ValueError("need a 9 by 9 table")
    optimum = classical(h)
    if type(total) is not int or optimum.weight != total:
        raise ValueError("counts must conserve every test trial")
    if type(alpha) not in (int, float) or not 1e-15 <= alpha < 1 or not isfinite(alpha):
        raise ValueError("invalid error probability")
    from .sentry import rational

    v, cost = rational(visibility), rational(price)
    if max(v, cost) > 1:
        raise ValueError("rates must lie in [0,1]")
    q = expected(h, program["policy"], v)
    gap = q - optimum.rate - cost
    epsilon = sqrt(-2 * log(alpha) / total)
    lower = float(gap) - epsilon
    return {
        "format": "blackout.holdout/1",
        "trials": total,
        "alpha": alpha,
        "visibility": str(v),
        "unit_price": str(cost),
        "achievable": float(q),
        "empirical_classical": float(optimum.rate),
        "net_gap": float(gap),
        "penalty": epsilon,
        "lower": lower,
        "decision": "positive under assumptions" if lower > 0 else "insufficient evidence",
        "scope": "One policy fixed before IID holdout. Population of questions. Born model, one pair per trial.",
    }
