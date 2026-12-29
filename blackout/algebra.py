"""Exact linear algebra for small instances. No floating eigensolver in a verdict."""

from fractions import Fraction as F


def quadratic(a, x):
    return sum(xi * yij * xj for xi, r in zip(x, a) for yij, xj in zip(r, x))


def negative_direction(a):
    """Return rational v with v^T a v < 0, or None for positive semidefinite.

    Eliminate a positive pivot by completing a square. A zero diagonal
    with a nonzero neighbor gives an indefinite principal 2-by-2 minor.
    """
    if not a:
        return None
    d = F(a[0][0])
    b = list(map(F, a[0][1:]))
    if d < 0:
        return [F(1)] + [F(0)] * len(b)
    if not d:
        for j, w in enumerate(b):
            if w:
                x = [F(0)] * len(a)
                x[j + 1] = 1
                x[0] = -(abs(a[j + 1][j + 1]) + 1) / (2 * w)
                return x
    t = [r[1:] for r in a[1:]]
    if d:
        t = [[e - p * q / d for e, q in zip(row, b)] for row, p in zip(t, b)]
    x = negative_direction(t)
    if x is None:
        return None
    return [(-sum(p * q for p, q in zip(b, x)) / d if d else F(0))] + x


def positive_definite(a):
    """Sylvester criterion by fraction-free elimination, for integer matrices."""
    a = [list(r) for r in a]
    prev = 1
    for i in range(len(a)):
        d = a[i][i]
        if d <= 0:
            return False
        for j in range(i + 1, len(a)):
            row = a[j]
            for k in range(j, len(a)):
                row[k] = (row[k] * d - a[i][j] * a[i][k]) // prev
        prev = d
    return True


def laplacian(m, a=None, b=None):
    n, k = len(m), len(m[0])
    network = [[0] * (n + k) for _ in range(n + k)]
    for i, row in enumerate(m):
        for j, w in enumerate(row):
            v = w if a is None else w * a[i] * b[j]
            network[i][i] += v
            network[j + n][j + n] += v
            network[i][j + n] = network[j + n][i] = -v
    return network


def potential(m, source, sink):
    """Unit voltage on a positive connected backbone. Return potential and conductance."""
    network = laplacian(m)
    p, q = source, len(m) + sink
    inside = [v for v in range(len(network)) if v not in (p, q)]
    a = [[F(network[i][j]) for j in inside] + [F(-network[i][p])] for i in inside]
    for j, row in enumerate(a):
        pivot = row[j]
        if not pivot:
            raise ValueError("floating component outside both terminals")
        a[j] = [t / pivot for t in row]
        for i, other in enumerate(a):
            if i != j and other[j]:
                a[i] = [e - other[j] * t for e, t in zip(other, a[j])]
    v = [F(0)] * len(network)
    v[p] = F(1)
    for i, row in zip(inside, a):
        v[i] = row[-1]
    return v, sum(e * t for e, t in zip(network[p], v))


def cut_capacity(m, p, q):
    """Minimum p-to-q cut by left-side enumeration, fixing the two endpoints."""
    n, k = len(m), len(m[0])
    out = None
    for bits in range(1 << n):
        if not (bits >> p & 1):
            continue
        cost = 0
        for j in range(k):
            x = y = 0
            for i in range(n):
                if bits >> i & 1:
                    x += m[i][j]
                else:
                    y += m[i][j]
            cost += x if j == q else min(x, y)
        out = cost if out is None else min(cost, out)
    return out


def bridge_rule(backbone, p, q, w):
    if w <= 0 or any(e < 0 for row in backbone for e in row) or backbone[p][q] != 0:
        raise ValueError("choose a vacant crossing on a positive backbone")
    _, g = potential(backbone, p, q)
    cut = cut_capacity(backbone, p, q)
    return {
        "conductance": str(g),
        "cut": cut,
        "weight": w,
        "classical_unchanged": w <= cut,
        "opens_gap": (g < w) if w <= cut else None,
    }
