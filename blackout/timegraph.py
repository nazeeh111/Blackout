"""Clock graph experiment. See docs/theory.md for the resource definition.

Agents are called at different times. They learn a uniform private bit only
at their own call, and must answer immediately. A signed 2x2 rule scores
those two responses. Exact ceiling for the benchmark is Tsirelson's bound.
"""

from fractions import Fraction as F
from math import sqrt

from .solver import certify, limits

# Bits arrive in the order encoded by the published hardware settings.
RULE = ((1, -1), (1, 1))


def graph_bound(clock, budget=0):
    """Upper bound, allowing unlimited same-beat boxes plus budget extra links.

    Clock entries are integer masses chosen independently of the resources.
    This routine permits the most favorable directed pre-allocation. The bound
    is deliberately liberal, not an assertion that its score is attainable.
    """
    k = len(clock)
    if type(budget) is not int or budget < 0 or not 1 <= k <= 512:
        raise ValueError("bad clock budget")
    if any(len(r) != k or any(type(w) is not int or w < 0 for w in r) for r in clock):
        raise ValueError("clock must be square, with nonnegative integer counts")
    total = sum(map(sum, clock))
    if not total:
        raise ValueError("no occupied time cells")
    covered = sum(clock[i][i] for i in range(k))
    extra = sorted(
        (w for i, row in enumerate(clock) for j, w in enumerate(row) if i != j), reverse=True
    )
    return F(3, 4) + F(covered + sum(extra[:budget]), 4 * total)


def uniform(k):
    if type(k) is not int or not 2 <= k <= 512:
        raise ValueError("choose 2..512 beats")
    return [[int(i != j) for j in range(k)] for i in range(k)]


def links_beaten(k, score):
    """Number of fixed off-diagonal links strictly beaten on the complete clock."""
    if not 2 <= k <= 512 or not F(3, 4) < score <= 1:
        return None
    v = (4 * score - 3) * k * (k - 1)
    return (v.numerator - 1) // v.denominator


def analyze(k=16):
    from .receiver import PRECISION, fixed_cap
    from .wiring import layout

    uniform(k)
    c = certify(RULE)
    local, score, _ = limits(c)
    b = links_beaten(k, score)
    limit = graph_bound(uniform(k), b)
    return dict(
        beats=k,
        time_pairs=k * (k - 1),
        fixed_links=b,
        upper=str(limit),
        next_upper=str(graph_bound(uniform(k), b + 1)),
        minimum_off_diagonal_boxes=b + 1,
        non_signalling_layout=list(layout(k, b + 1)),
        independent_quantum_upper=fixed_cap(k - 1) / PRECISION,
        classical=float(local),
        witness=float(score),
        witness_fraction=str(score),
        margin_pp=100 * float(score - limit),
    )


def solve_clock(clock, *, visibility, coherence, jitter=0):
    """Without communication, dephasing depends on the time each half is stored.

    The toy phase-damping model uses equatorial measurements on Phi+,
    reversing the Y component on the right. Independent phase flips until
    each local read, and independent Gaussian calibration jitter in radians.
    """
    from math import exp

    graph_bound(clock)
    if not 0 <= visibility <= 1 or not 0 < coherence or not 0 <= jitter <= 10:
        raise ValueError("bad timing parameters")
    weighted = sum(
        w * exp(-(i + j) / coherence) for i, row in enumerate(clock) for j, w in enumerate(row)
    )
    contrast = visibility * exp(-jitter * jitter) * weighted / sum(map(sum, clock))
    return 0.5 + contrast / (2 * sqrt(2))
