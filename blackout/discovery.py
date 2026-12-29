"""Seeded evolutionary search over fixed-information, one-edit world pairs."""

from __future__ import annotations

from random import Random

from .game import classical, matrix
from .solver import certify, learn, summary
from .switch import constrained, predict, threshold, with_edge


def connected(m):
    n = len(m)
    adjacency = [set() for _ in range(n + len(m[0]))]
    for i, r in enumerate(m):
        for j, w in enumerate(r):
            if w:
                adjacency[i].add(n + j)
                adjacency[n + j].add(i)
    visited, stack = {0}, [0]
    while stack:
        for v in adjacency[stack.pop()].difference(visited):
            visited.add(v)
            stack.append(v)
    return len(visited) == len(adjacency)


def fitness(m):
    """Evaluate the off and on orientations at (0,0). No reward for classical drift."""
    base = with_edge(m, 0, 0, 0)
    if not connected(base):
        return None
    left, right = constrained(base, 0, 0, 1), constrained(base, 0, 0, -1)
    if left[0] != right[0]:
        return None
    a, b = (threshold(base, 0, 0, x[1]) for x in (left, right))

    def close(t):
        return t is not None and t <= m[0][0]

    if close(a) == close(b):
        return None
    cold = with_edge(m, 0, 0, m[0][0] if close(a) else -m[0][0])
    hot = with_edge(m, 0, 0, -cold[0][0])
    rate = float(classical(cold).rate)
    val, *_ = learn(hot, restarts=1, steps=48, tol=1e-10)
    return val - rate, cold, hot


def breed(seed=97, rounds=20, batch=80, n=3):
    """Mutate whole signed matrices, with a fixed intervention coordinate.

    The first family seeds feasibility. Half the first population is unrelated.
    Duplicate genomes are consumed but never evaluated twice.
    """
    if n < 3 or n > 6 or rounds < 1 or batch < 2:
        raise ValueError("3 to 6 rows, at least one generation and two proposals required")
    rng = Random(seed)

    def start(scale):
        h = [[0] * n for _ in range(n)]
        # Replace a tied pair of two-edge branches by a three-edge route per arm.
        # One weak link on one arm, a uniform arm on the other.
        h[0][0] = 3 * scale
        h[0][1], h[1][1], h[1][0] = scale, scale, scale
        h[0][2], h[2][2], h[2][0] = 4 * scale, -scale, 4 * scale
        for i in range(3, n):
            h[i][0] = h[i][i] = 1
        return tuple(map(tuple, h))

    def mutate(m):
        h = [list(row) for row in m]
        for _ in range(rng.choice([1, 1, 1, 2, 3, 6])):
            i, j = rng.randrange(n), rng.randrange(n)
            x = h[i][j]
            h[i][j] = max(
                -32,
                min(
                    32, rng.choice([x + 1, x - 1, x + rng.randint(-3, 3), -x, 0, rng.randint(-12, 12)])
                ),
            )
        h[0][0] = max(abs(h[0][0]), 1)
        return tuple(map(tuple, h))

    seen, leaders, progress = set(), [], []
    valid = 0
    for g in range(rounds):
        pool = leaders[:]
        for i in range(batch):
            if not g and i == 0:
                m = start(2)
            elif not g and i % 2:
                m = tuple(
                    tuple(rng.randint(1, 15) if not (i + j) else rng.randint(-7, 7) for j in range(n))
                    for i in range(n)
                )
            else:
                p = (
                    rng.choice(leaders)[1]
                    if leaders and rng.random() > 0.08
                    else start(rng.randint(1, 5))
                )
                m = mutate(with_edge(p, 0, 0, abs(p[0][0])))
            if m in seen:
                continue
            seen.add(m)
            result = fitness(m)
            if result is not None:
                valid += 1
                pool.append(result)
        leaders = sorted(pool, reverse=True)[: max(3, batch // 6)]
        if not leaders:
            raise RuntimeError("search found no feasible pair")
        progress.append(round(100 * leaders[0][0], 8))
    _, cold, hot = leaders[0]
    certs = [certify(m) for m in (cold, hot)]
    return {
        "algorithm": "elitist signed-matrix mutation",
        "seed": seed,
        "rounds": rounds,
        "batch": batch,
        "unique": len(seen),
        "switches": valid,
        "best_pp": progress,
        "edit": [0, 0],
        "rule": predict(cold, 0, 0),
        "summary": [summary(c) for c in certs],
    }, certs


def random_networks(seed, count):
    rng = Random(seed)
    for i in range(count):
        n, k = rng.randint(2, 6), rng.randint(2, 7)
        a = [[rng.choice([0, 0, 1, 1, 1, -1]) * rng.randint(1, 9) for _ in range(k)] for _ in range(n)]
        a[0][0] = rng.choice([1, 2, 3, -2])
        yield matrix(a)


def test_rule(seed=1789, count=128):
    """Hold out shapes, weights and non-star frustration. Record every failure."""
    tested = off = flips = 0
    miss = []
    cases = []
    for i, m in enumerate(random_networks(seed, count)):
        p = q = 0
        prediction = predict(m, p, q)
        variants = [with_edge(m, p, q, t * abs(m[p][q])) for t in (1, -1)]
        c = [classical(a) for a in variants]
        neutral = c[0].bias == c[1].bias
        if neutral != prediction["neutral"]:
            miss.append(i)
        if neutral:
            tested += 1
            pair = [certify(a) for a in variants]
            actual = [b["advantage"] for b in pair]
            flips += int(actual[0] != actual[1])
            off += 2 - sum(actual)
            if actual != prediction["gaps"]:
                miss.append(i)
            cases.append(
                {
                    "index": i,
                    "matrix": m,
                    "prediction": prediction,
                    "limits": [summary(b) for b in pair],
                }
            )
    return {
        "seed": seed,
        "tested": count,
        "neutral": tested,
        "off": off,
        "flips": flips,
        "mismatches": miss,
        "cases": cases,
    }
