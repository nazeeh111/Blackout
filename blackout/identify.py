"""Infer a forecast mission up to exact equivalence, conditional on a trusted family.

Only signed training counts enter identify(). Encountered signs are taken as
noiseless. An unseen edge is unknown, never evidence of absence. This baseline
is deliberately given more structural knowledge than the program optimizer.
"""

from __future__ import annotations

from itertools import product
from math import pi

from .game import edge_list, matrix
from .solver import unit


def pattern(late, flip):
    """Fix the gauge by ordering the early settings by preview index."""
    early = [x for x in range(3) if x != late]
    labels = [None] * 9
    for bit, x in enumerate(early):
        labels[3 * x] = bit
    labels[3 * late + 1] = flip
    labels[3 * late + 2] = 1 - flip
    return labels


def base_sign(a, b):
    return -1 if a == b == 1 else 1


def propagate(edges, left, right):
    """Two-color each observed component. Each root sign is free."""
    graph = [[] for _ in range(18)]
    for i, j, w in edges:
        if (left[i] is None) != (right[j] is None):
            return None
        residual = (1 if w > 0 else -1) * base_sign(left[i], right[j])
        graph[i].append((j + 9, residual))
        graph[j + 9].append((i, residual))
    signs = [0] * 18
    roots = [-1] * 18
    for root in range(18):
        if signs[root]:
            continue
        todo = [root]
        signs[root] = 1
        roots[root] = root
        while todo:
            u = todo.pop()
            for v, s in graph[u]:
                guess = s * signs[u]
                if signs[v] and signs[v] != guess:
                    return None
                if not signs[v]:
                    signs[v] = guess
                    roots[v] = root
                    todo.append(v)
    return signs, roots


def axis_table(labels, signs, wing):
    out = []
    for label, sign in zip(labels, signs):
        if label is None:
            out.append(sign)
        else:
            theta = (pi / 4 - label * pi / 2) if wing else label * pi / 2
            a, b, d = unit(theta)
            out.append([sign * a, sign * b, d])
    return out


def identify(counts):
    """Scan 36 templates and all consistent sign completions without enumerating 2^18.

    A unique verdict means every allowed hypothesis has the same signed support,
    not that these finite observations establish family membership in nature.
    """
    m = matrix(counts)
    if (len(m), len(m[0])) != (9, 9):
        raise ValueError("need a 9 by 9 signed count matrix")
    edges = edge_list(m)
    feasible = 0
    chosen = None
    prediction = None
    unique = True
    for la, lb, fa, fb in product(range(3), range(3), range(2), range(2)):
        x = pattern(la, fa)
        y = pattern(lb, fb)
        solution = propagate(edges, x, y)
        if solution is None:
            continue
        feasible += 1
        signs, roots = solution
        support = []
        for i, j in product(range(9), repeat=2):
            if (x[i] is None) != (y[j] is None):
                support.append(0)
            else:
                # Relative signs between different components remain undetermined.
                if roots[i] != roots[9 + j]:
                    unique = False
                support.append(base_sign(x[i], y[j]) * signs[i] * signs[j + 9])
        if chosen is None:
            prediction = support
            chosen = {
                "policy": [axis_table(x, signs[:9], 0), axis_table(y, signs[9:], 1)],
                "times": [[int(la == i) for i in range(3)], [int(lb == i) for i in range(3)]],
            }
        elif support != prediction:
            unique = False
    result = {
        "hypotheses": feasible,
        "distinct_observed": len(edges),
        "scope": "assuming an exact forecast family and noiseless labels",
    }
    if not feasible:
        return {**result, "status": "contradiction", "decision": "abstain"}
    if not unique:
        return {**result, "status": "ambiguous", "decision": "abstain", "first_fit": chosen}
    return {
        **result,
        "status": "unique",
        "decision": "use conditional solution",
        "first_fit": chosen,
        "recovered_signs": [prediction[i : i + 9] for i in range(0, 81, 9)],
    }
