"""Two deadlines, a single pair, independent stopping rules.

A detector secretly selects a local transcript coordinate 3*x (the first
action) or 3*x+1+z (the second). Both actions are always issued. Neither
terminal receives the selector. x is known now. z is revealed a beat later.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import cos, pi, sin, sqrt, tanh
from random import Random

from .game import classical, edge_list, mass, matrix, rectangle_bound
from .solver import certify, dot, limits, unit


def interferometer(a, b, exposure):
    """Integer quadratures at a balanced combiner. Exposure multiplies contrast."""
    return matrix(
        [
            [exposure[i // 3][j // 3] * (x * u + y * v) for j, (u, v) in enumerate(b)]
            for i, (x, y) in enumerate(a)
        ]
    )


def geometry():
    return {
        "a": [[20, 0], [2, 1], [1, -1], [1, 20], [-1, 1], [1, 2], [1, 1], [21, 1], [-2, 19]],
        "b": [[14, 15], [1, 2], [1, 1], [14, -13], [2, -1], [1, -1], [1, 0], [14, 13], [15, -15]],
        "exposure": [[2, 2, 7], [2, 2, 7], [7, 7, 2]],
    }


def instrument(world):
    return interferometer(world["a"], world["b"], world["exposure"])


@dataclass(frozen=True)
class Rule:
    wait: bool
    first: int
    echo: tuple[int, int]
    angles: tuple[float, float, float]


def begin(rule):
    """Irrevocable early instruction: constant or one spin measurement."""
    return ("constant", rule.first) if rule.wait else ("measure", rule.angles[0])


def finish(rule, z, old):
    """Never pass a remote value here. old is the local committed first bit."""
    if z not in (0, 1):
        raise ValueError("bad echo")
    if rule.wait:
        return ("measure", rule.angles[1 + z])
    return ("constant", rule.echo[z] * old)


def fly(left, right, i, j, rng, visibility=1.0):
    """One central simulator. The first measurement can finish before the next cue.

    A stored measurement is a local bit plus a conditional state at the
    simulator, inaccessible to both actors. No simulator seed is an observation.
    """
    if not 0 <= visibility <= 1:
        raise ValueError("invalid visibility")
    pending = None

    def read(request):
        nonlocal pending
        typ, x = request
        if typ == "constant":
            return x
        if pending is None:
            s = rng.choice((-1, 1))
            pending = x, s
            return s
        angle, s = pending
        return s if rng.random() < (1 + visibility * cos(angle - x)) / 2 else -s

    a = left[i // 3]
    b = right[j // 3]
    a0, b0 = read(begin(a)), read(begin(b))
    # The second indicators are sampled/revealed strictly after the first outputs.
    z = i % 3 - 1 if i % 3 else rng.randrange(2)
    w = j % 3 - 1 if j % 3 else rng.randrange(2)
    a1, b1 = read(finish(a, z, a0)), read(finish(b, w, b0))
    return (a0, a1), (b0, b1)


def evidence(m, rng, episodes):
    """Learn a reward model from logged play, not the referee's hidden table.

    The training log reveals scored coordinates and reward *after* the flight.
    For XOR rewards one can recover the target of each visited edge from the
    two scored actions and the team reward. No feedback during execution.
    """
    boot = [Rule(bool(x % 2), 1, (1, -1), (1.0, 2.0, 3.0)) for x in range(3)]
    edges = edge_list(m)
    draws = rng.choices(edges, weights=[abs(w) for _, _, w in edges], k=episodes)
    seen = [[0] * 9 for _ in range(9)]
    for i, j, w in draws:
        a, b = fly(boot, boot, i, j, rng)
        f = a[int(i % 3 != 0)] * b[int(j % 3 != 0)]
        reward = int(w * f > 0)
        seen[i][j] += (2 * reward - 1) * f
    return matrix(seen)


def point(params):
    """Expected constant, Z and X coefficients for each scored action.

    One block has wait logit, first constant logit, two echo logits and
    three Ry angles. tanh controls a randomized sign, not a measurement.
    Return the Jacobian alongside each expected measurement.
    """
    rows = []
    jac = []
    for idx in range(3):
        p = idx * 7
        t, h, u, v, *angles = params[p : p + 7]
        d = (1 + tanh(t)) / 2
        g = 2 * d * (1 - d)
        c = tanh(h)
        x, y = cos(angles[0]), sin(angles[0])
        rows.append((d * c, (1 - d) * x, (1 - d) * y))
        jac.append(
            [
                (p, g * c, -g * x, -g * y),
                (p + 1, d * (1 - c * c), 0, 0),
                (p + 4, 0, -(1 - d) * y, (1 - d) * x),
            ]
        )
        for z, e in enumerate((tanh(u), tanh(v))):
            r, s = cos(angles[1 + z]), sin(angles[1 + z])
            rows.append((0, (1 - d) * e * x + d * r, (1 - d) * e * y + d * s))
            jac.append(
                [
                    (p, 0, g * (r - e * x), g * (s - e * y)),
                    (p + 2 + z, 0, (1 - d) * (1 - e * e) * x, (1 - d) * (1 - e * e) * y),
                    (p + 4, 0, -(1 - d) * e * y, (1 - d) * e * x),
                    (p + 5 + z, 0, -d * s, d * r),
                ]
            )
    return rows, jac


def objective(edges, weights, params, visibility=1.0):
    """Exact expected return and simultaneous derivatives for both local actors."""
    a, da = point(params[:21])
    b, db = point(params[21:])
    adj_a = [[0.0, 0.0, 0.0] for _ in a]
    adj_b = [[0.0, 0.0, 0.0] for _ in b]
    score = 0.5
    for i, j, w in edges:
        p = w / (2 * weights)
        for k, f in enumerate((p, p * visibility, p * visibility)):
            adj_a[i][k] += f * b[j][k]
            adj_b[j][k] += f * a[i][k]
            score += f * a[i][k] * b[j][k]
    grad = [0.0] * 42
    for base, adj, jac in ((0, adj_a, da), (21, adj_b, db)):
        for (r, s, t), entries in zip(adj, jac):
            for k, x, y, z in entries:
                grad[base + k] += x * r + y * s + z * t
    return score, grad


def discrete(params):
    def sign(x):
        return 1 if x >= 0 else -1

    rules = []
    for k in range(0, 42, 7):
        t, h, u, v, *a = params[k : k + 7]
        rules.append(Rule(t > 0, sign(h), (sign(u), sign(v)), tuple(a)))
    return rules[:3], rules[3:]


def axes(rules):
    out = []
    for r in rules:
        if r.wait:
            out.extend([r.first, unit(r.angles[1]), unit(r.angles[2])])
        else:
            x, y, d = unit(r.angles[0])
            out.extend([[e * x, e * y, d] for e in (1, *r.echo)])
    return out


def exact_score(m, policies, visibility=F(1)):
    a, b = map(axes, policies)
    s = F(0)
    for i, j, w in edge_list(m):
        if isinstance(a[i], int) or isinstance(b[j], int):
            if isinstance(a[i], int) and isinstance(b[j], int):
                s += w * a[i] * b[j]
        else:
            s += w * visibility * dot(a[i], b[j])
    return (1 + s / mass(m)) / 2


def fit(m, seed, steps=230, restarts=4, visibility=1.0, episodes=6000):
    """Central offline training, then harden the logits. No test return in selection."""
    rng = Random(seed)
    observed = evidence(m, rng, episodes) if episodes else m
    edges, w = edge_list(observed), mass(observed)
    winner = None
    for _ in range(restarts):
        params = [rng.gauss(0, 0.3) if k % 7 < 4 else rng.uniform(-pi, pi) for k in range(42)]
        mu, nu = [0.0] * 42, [0.0] * 42
        curve = []
        for step in range(1, steps + 1):
            score, grad = objective(edges, w, params, visibility)
            if step % 10 == 1 or step == steps:
                curve.append(round(score, 8))
            for k, g in enumerate(grad):
                mu[k] = 0.9 * mu[k] + 0.1 * g
                nu[k] = 0.999 * nu[k] + 0.001 * g * g
                params[k] += (
                    0.073 * (mu[k] / (1 - 0.9**step)) / (sqrt(nu[k] / (1 - 0.999**step)) + 1e-9)
                )
        hard = discrete(params)
        metric = float(exact_score(observed, hard, visibility))
        if winner is None or metric > winner[0]:
            winner = (metric, hard, curve)
    return winner


ALL = frozenset(range(9))
FIRST = frozenset([0, 3, 6])
GROUPS = tuple(frozenset(range(3 * x, 3 * x + 3)) for x in range(3))


def fixed_ns(m):
    """Unavoidable losses for each fixed pair of times, even for no-signalling boxes.

    At beat zero all replies within a given preview share one measurement,
    at beat one all first replies precede use. Each compatible rectangle is
    classical. Partitioning prevents double-counting its forced losses.
    """

    def loss(rows, cols):
        return rectangle_bound(m, sorted(rows), sorted(cols))

    scores = {}
    for early_choice, r in product(("early", "late"), repeat=2):
        left = GROUPS if early_choice == "early" else [FIRST]
        right = GROUPS if r == "early" else [FIRST]
        forced = max(
            max(loss(x, ALL) + loss(ALL - x, y), loss(ALL, y) + loss(x, ALL - y))
            for x in left
            for y in right
        )
        scores[early_choice + "/" + r] = mass(m) - forced
    return scores


def fresh_ns(m):
    """Both beats may use arbitrary fresh no-signalling resources, classical carry only.

    Fix one party's preview x. Its complete first-beat record screens off its
    later z from the other party's first action. Thus the rectangle GROUP x
    versus FIRST has a local model. Score disjoint rectangles in both orders.
    """

    def loss(rows, cols):
        return rectangle_bound(m, sorted(rows), sorted(cols))

    a = sum(loss(FIRST, g) + loss(g - FIRST, FIRST) for g in GROUPS)
    b = sum(loss(g, FIRST) + loss(FIRST, g - FIRST) for g in GROUPS)
    return mass(m) - max(a, b)


def one_fixed(m):
    """One side fixed, other side unrestricted. Classical rectangle plus XOR dual."""
    results = {}
    for wing, h in enumerate((m, tuple(zip(*m)))):
        for clock, groups in (("early", GROUPS), ("late", [FIRST])):
            bounds = []
            for rows in groups:
                sub = tuple(h[i] for i in sorted(ALL - rows))
                other = mass(sub) * limits(certify(sub))[2] if mass(sub) else F(0)
                allowed = classical(tuple(h[i] for i in sorted(rows))).won
                bounds.append((other + allowed) / mass(m))
            results[str(wing) + "/" + clock] = min(bounds)
    return results


def controls(m):
    c = classical(m)
    fixed = {k: v / c.weight for k, v in fixed_ns(m).items()}
    fresh = fresh_ns(m) / c.weight
    one = {k: float(v) for k, v in one_fixed(m).items()}
    return {
        "classical": float(c.rate),
        "fixed_both_ns": fixed,
        "fresh_ns": fresh,
        "fixed_one_quantum": one,
        "ceiling": max(fresh, max(fixed.values()), max(one.values())),
    }


def budget_summary(m, policies):
    w = mass(m)
    x = sum(abs(s) for i, j, s in edge_list(m) if policies[0][i // 3].wait != policies[1][j // 3].wait)
    return {
        "left": [int(p.wait) for p in policies[0]],
        "right": [int(p.wait) for p in policies[1]],
        "different_beats": x / w,
        "score": float(exact_score(m, policies)),
        "noisy_97": float(exact_score(m, policies, F(97, 100))),
    }
