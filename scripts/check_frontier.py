"""Independent witnesses for the one-percent example. Standard library only.

Start at the decision threshold, with a direct integer binomial coefficient.
The engine and general audit start at the mode. The tie probabilities here
are small rational numbers chosen independently of the trained model.
"""

from fractions import Fraction as F
from math import comb

LEVEL = F(1, 80)
MIN_POWER = F(9, 10)
EFFECT = F(1, 100)
UNIT = 10**60


def require(ok):
    if not ok:
        raise ArithmeticError("The one-percent decision was not established")


def tail(n, k, p):
    """Enclose the equality atom and strict upper tail in integer units."""
    a, b = p.numerator, p.denominator - p.numerator
    raw = comb(n, k) * a**k * b ** (n - k)
    denominator = (a + b) ** n
    low = (raw * UNIT) // denominator
    high = low + 1
    atom = F(low, UNIT), F(high, UNIT)
    lower = upper = 0
    for j in range(k, n):
        num = (n - j) * a
        den = (j + 1) * b
        low = low * num // den
        high = (high * num + den - 1) // den
        lower += low
        upper += high
        if high <= 1 and num <= den:
            # All further mass ratios decrease.
            upper += n - j - 1
            break
    return (F(lower, UNIT), F(upper, UNIT)), atom


def local():
    # The two laws have means 0 and .01 on a sign.
    zero, one = F(1, 2), F(101, 200)
    n, k, t = 124109, 62449, F(191, 1024)
    (_, a), (_, b) = tail(n, k, zero)
    (c, _), (d, _) = tail(n, k, one)
    size, power = a + b * t, c + d * t
    require(size <= LEVEL and power >= MIN_POWER)
    # Likelihood-ratio dual at the smaller cap.
    (a, _), (bl, bu) = tail(n - 1, k, zero)
    (_, c), (dl, du) = tail(n - 1, k, one)
    ratio = du / bl if LEVEL >= a else dl / bu
    limit = c + (LEVEL - a) * ratio
    require(limit < MIN_POWER)
    return n, size, power, limit


def no_minus(n, z, d):
    # Probability of more than four pluses and no minus, then of
    # exactly four pluses and no minus. All operations are rational.
    positive = (z + d) / 2
    neutral = 1 - z
    mass = neutral**n
    rest = (positive + neutral) ** n - mass
    for i in range(4):
        mass = mass * (n - i) * positive / ((i + 1) * neutral)
        rest -= mass
    return rest, mass


def joint():
    n, t = 763, F(163, 512)
    grid = 1 << 33

    def risk(i):
        a, b = no_minus(n, F(i, grid), 0)
        return a + t * b

    # The Bernstein coefficients increase then decrease. Thus the
    # continuous maximum lies within one cell of the best grid point.
    left, right = 0, grid - 1
    while left < right:
        m = (left + right) // 2
        if risk(m) < risk(m + 1):
            left = m + 1
        else:
            right = m
    require(0 < left < grid - 1)
    size = (risk(left) + F(n, grid)) * (1 + F(1, 10**8)) ** n
    x, y = no_minus(n, EFFECT, EFFECT)
    power = x + t * y
    require(size <= LEVEL and power >= MIN_POWER)
    z = F(29739590508, 1 << 42)
    require(z <= 2 * EFFECT / (1 + EFFECT))
    a, b = no_minus(n - 1, z, 0)
    c, d = no_minus(n - 1, EFFECT, EFFECT)
    limit = c + (LEVEL - a) * d / b
    require(limit < MIN_POWER)
    return n, size, power, limit


def outward(value, up):
    tick = 10**10
    v = -((-value * tick) // 1) if up else (value * tick) // 1
    return v / tick


if __name__ == "__main__":
    for name, case in [("local", local), ("joint", joint)]:
        count, size, power, prior = case()
        print(
            f"{name:5s} {count:6d} copies | size <= {outward(size, True):.10f} | "
            f"power >= {outward(power, False):.10f} | at {count - 1} power <= {outward(prior, True):.10f}"
        )
