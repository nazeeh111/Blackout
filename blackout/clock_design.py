"""Design the coupling between two public *marginal* deadline laws.

Two adversaries play a finite game. The designer varies only the joint
sampling law. The opponent allocates the maximum possible independent
quantum excess subject to both variance budgets. The solver emits a
primal and a dual. No solver code is needed to check their common value.
"""

from __future__ import annotations

import re
from fractions import Fraction as F
from math import isqrt

ROOT2 = F(isqrt(2 * 10**32), 10**16)


def integer(x, lo, hi):
    if type(x) is not int or not lo <= x <= hi:
        raise ValueError(f"expected an integer in [{lo},{hi}]")
    return x


def _rational(x):
    if type(x) not in (str, int) or (
        type(x) is str
        and (len(x) > 128 or not re.fullmatch(r"[+-]?(?:[0-9]+(?:/[0-9]+|\.[0-9]*)?|\.[0-9]+)", x))
    ):
        raise ValueError("use a string fraction or an integer")
    try:
        q = F(x)
    except ZeroDivisionError as exc:
        raise ValueError("zero denominator") from exc
    if max(q.numerator.bit_length(), q.denominator.bit_length()) > 128:
        raise ValueError("use coefficients of at most 128 bits per term")
    return q


def _text(q):
    """Render derived integers without relying on Python's decimal digit limit."""

    def integer_text(v):
        if v < 0:
            return "-" + integer_text(-v)
        if v.bit_length() < 1700:
            return str(v)
        scale = 10**500
        digits = []
        while v:
            v, d = divmod(v, scale)
            digits.append(str(d).zfill(500))
        return "".join(reversed(digits)).lstrip("0")

    if q.denominator == 1:
        return integer_text(q.numerator)
    return integer_text(q.numerator) + "/" + integer_text(q.denominator)


def _pivot(rows, basis, i, enter):
    """Sparse exact pivot. Column -1 holds the right hand side."""
    row = rows[i]
    scale = row[enter]
    ref = {k: v / scale for k, v in row.items()}
    for j, other in enumerate(rows):
        if i == j:
            continue
        a = other.get(enter)
        if a:
            for k, b in ref.items():
                z = other.get(k, 0) - a * b
                if z:
                    other[k] = z
                else:
                    other.pop(k, None)
    rows[i] = ref
    basis[i] = enter


def _minimize_violations(rows, basis, cost, limit):
    """Maximize a linear objective on a feasible equality tableau (Bland)."""
    for _ in range(20000):
        reduced = cost.copy()
        for j, row in zip(basis, rows):
            price = cost.get(j, 0)
            if price:
                for k, q in row.items():
                    reduced[k] = reduced.get(k, 0) - price * q
        enter = min((k for k, c in reduced.items() if 0 <= k < limit and c > 0), default=None)
        if enter is None:
            return reduced
        choices = [
            (row.get(-1, F(0)) / row[enter], basis[i], i)
            for i, row in enumerate(rows)
            if row.get(enter, 0) > 0
        ]
        if not choices:
            raise ValueError("unbounded objective")
        _pivot(rows, basis, min(choices)[2], enter)
    raise ValueError("pivot budget exhausted, use a smaller clock")


def _game(a, b, cells):
    n = len(a)
    m = len(b)
    e = len(cells)
    cover = e
    slack = cover + n + m
    artificial = slack + e
    rows = [{artificial + i: F(1), -1: F(q)} for i, q in enumerate(a + b)]
    basis = list(range(artificial, artificial + n + m))
    for index, (i, j, _) in enumerate(cells):
        rows[i][index] = F(1)
        rows[n + j][index] = F(1)
        rows.append({index: F(1), cover + i: F(-1), cover + n + j: F(-1), slack + index: F(1)})
        basis.append(slack + index)
    phase_one = {artificial + i: F(-1) for i in range(n + m)}
    infeas = _minimize_violations(rows, basis, phase_one, artificial + n + m)
    if infeas.get(-1, 0):
        raise ValueError("the allowed calls cannot realize both marginals")
    for i in reversed(range(len(basis))):
        if basis[i] < artificial:
            continue
        key = next((k for k, v in rows[i].items() if 0 <= k < artificial and v), None)
        if key is None:
            rows.pop(i)
            basis.pop(i)
        else:
            _pivot(rows, basis, i, key)
    pay = {i: s for i, (_, _, s) in enumerate(cells)}
    pay.update({cover + i: F(-1) for i in range(n + m)})
    reduced = _minimize_violations(rows, basis, pay, artificial)
    values = {j: r.get(-1, 0) for j, r in zip(basis, rows)}
    potential = [-reduced.get(artificial + i, 0) for i in range(n + m)]
    prices = [values.get(cover + i, 0) for i in range(n + m)]
    joint = [[F(0) for j in b] for i in a]
    opponent = [[F(0) for j in b] for i in a]
    for index, (i, j, _) in enumerate(cells):
        joint[i][j] = values.get(index, 0)
        opponent[i][j] = -reduced.get(slack + index, 0)
    return joint, prices, potential, opponent, -reduced.get(-1, F(0))


def design(spec):
    """Score ratios express excess above 75% in units of one pure CHSH bonus.

    The input is a pair of integer histograms and either rational score
    ratios or null for forbidden pairs. Local controls must be the same
    across all joint cells sharing the corresponding local deadline.
    """
    if type(spec) is not dict or set(spec) != {"rows", "columns", "bonus"}:
        raise ValueError("need rows, columns and bonus")
    a, b, table = spec["rows"], spec["columns"], spec["bonus"]
    if not all(type(v) is list and 1 <= len(v) <= 12 for v in [a, b]):
        raise ValueError("use 1..12 positive weights per side")
    for q in a + b:
        integer(q, 1, 10**9)
    if (
        type(table) is not list
        or len(table) != len(a)
        or any(type(row) is not list or len(row) != len(b) for row in table)
    ):
        raise ValueError("bonus table must have one cell per deadline pair")
    if sum(a) != sum(b):
        raise ValueError("marginals need equal total weight")
    cells = []
    for i, row in enumerate(table):
        for j, t in enumerate(row):
            if t is None:
                continue
            s = _rational(t)
            if not -8 <= s <= 1:
                raise ValueError("bonus ratios must be in [-8,1]")
            cells.append((i, j, s))
    joint, cover, potential, adversary, value = _game(a, b, cells)
    n = len(a)
    T = sum(a)

    def matrix_text(arr):
        return [[_text(q) for q in row] for row in arr]

    return dict(
        format="blackout.clock-design/1",
        spec=spec,
        mass=matrix_text(joint),
        left_cover=list(map(_text, cover[:n])),
        right_cover=list(map(_text, cover[n:])),
        prices=list(map(_text, potential)),
        adversary=matrix_text(adversary),
        margin_units=_text(F(value, T)),
        guaranteed_pp=100 * float(value / T) * (2**0.5 - 1) / 4,
    )


def stars(leaves=5, retention="1", visibility="1"):
    """Aligned, half-turn and optimized couplings, same deadline frequencies."""
    m = integer(leaves, 1, 11)
    decay = _rational(retention)
    v = _rational(visibility)
    if not 0 <= decay <= 1 or not 0 <= v <= 1:
        raise ValueError("probability out of range")
    a = [m] + [1] * m

    # Correlation contrast is v*decay**(i+j). Use a lower approximation
    # in bonus units. Truncation to trillionths is always toward −infinity.
    def ratio(i, j):
        q = 1 - (2 + ROOT2 + F(1, 10**16)) * (1 - v * decay ** (i + j))
        return str(F(q * 10**12 // 1, 10**12))

    spec = dict(rows=a, columns=a, bonus=[[ratio(i, j) for j in range(m + 1)] for i in range(m + 1)])
    aligned = [[w if i == j else 0 for j in range(m + 1)] for i, w in enumerate(a)]
    crossed = [[int((i == 0) != (j == 0)) for j in range(m + 1)] for i in range(m + 1)]

    def bonus(p):
        return sum(p[i][j] * F(spec["bonus"][i][j]) for i in range(m + 1) for j in range(m + 1)) / (
            2 * m
        )

    return dict(
        leaves=m,
        retention=str(decay),
        visibility=str(v),
        aligned=dict(mass=aligned, ceiling_units="1", margin_units=str(bonus(aligned) - 1)),
        crossed=dict(
            mass=crossed, ceiling_units=str(F(1, m)), margin_units=str(bonus(crossed) - F(1, m))
        ),
        optimal=design(spec),
    )
