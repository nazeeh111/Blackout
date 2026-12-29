"""A finite-horizon reservation game. Shared decisions precede fresh private cues."""

from __future__ import annotations

from fractions import Fraction as F
from functools import lru_cache
from random import Random

from .solver import limits

# ID, public weather, priority cargo, fresh contrast in permille, next-weather weights.
ROUTES = (
    ("launch", "Amber pass", 85, 955, [2, 2, 2, 3, 1]),
    ("hot", "Sunken ring", 145, 993, [4, 2, 2, 1, 1]),
    ("loop", "Ice channel", 130, 982, [1, 1, 2, 3, 3]),
    ("launch", "Static front", 170, 651, [1, 1, 2, 1, 5]),
    ("launch", "Evacuation", 255, 984, [3, 2, 2, 2, 1]),
)
STEPS = 7
BUDGET = 2
DECAY = F(197, 200)


def rewards(certificates):
    """Each step either deploys the local optimum or consumes a full pair."""
    table = []
    for t in range(STEPS):
        row = []
        for key, _, points, start, _ in ROUTES:
            c, q, _ = limits(certificates[key])
            v = F(start, 1000) * DECAY**t
            pair = F(1, 2) + v * (q - F(1, 2))
            row.append([points * c, points * pair])
        table.append(row)
    return table


def bellman(table, transition):
    """Backward induction over public history compressed to time, stock and weather."""
    actions = {}
    margins = {}

    @lru_cache(None)
    def value(t, b, s):
        if t == STEPS:
            return F(0)
        options = []
        for u in range(1 + int(b > 0)):
            expected = sum(n * value(t + 1, b - u, j) for j, n in enumerate(transition[s])) / sum(
                transition[s]
            )
            options.append(table[t][s][u] + expected)
        actions[t, b, s] = int(len(options) > 1 and options[1] > options[0])
        if len(options) > 1:
            margins[t, b, s] = options[1] - options[0]
        return max(options)

    start = value(0, BUDGET, 0)
    # Make the controller total, even on trajectories inconsistent with its own choices.
    for t in reversed(range(STEPS)):
        for b in range(BUDGET + 1):
            for s in range(len(ROUTES)):
                value(t, b, s)
    return actions, margins, start


def evaluate(table, choices, transition):
    @lru_cache(None)
    def value(t, b, s):
        if t == STEPS:
            return F(0)
        use = choices[t, b, s]
        if use < 0 or use > min(1, b):
            raise ValueError("controller overdraw")
        return table[t][s][use] + sum(
            w * value(t + 1, b - use, j) for j, w in enumerate(transition[s])
        ) / sum(transition[s])

    return value(0, BUDGET, 0)


def fitted_model(seed, per_state):
    """Learn the unknown transition law by counts from a generative training environment."""
    rng = Random(seed)
    n = len(ROUTES)
    samples = []
    for *_, weights in ROUTES:
        trajectory = rng.choices(range(n), weights=weights, k=per_state)
        samples.append([trajectory.count(i) for i in range(n)])
    return samples


def train(certificates, seed=411, per_state=128):
    table = rewards(certificates)
    law = [x[4] for x in ROUTES]
    optimal, _, reference = bellman(table, law)
    estimates = fitted_model(seed, per_state)
    agent, margins, _ = bellman(table, estimates)
    greedy = {(t, b, s): int(b > 0 and table[t][s][1] > table[t][s][0]) for t, b, s in agent}
    classical = {k: 0 for k in agent}

    def pack(policy):
        return [
            [[policy.get((t, b, s), 0) for s in range(len(ROUTES))] for b in range(BUDGET + 1)]
            for t in range(STEPS)
        ]

    return {
        "format": "blackout.expedition/1",
        "steps": STEPS,
        "stock": BUDGET,
        "decay": float(DECAY),
        "routes": [
            dict(world=k, name=name, cargo=w, contrast=v / 1000, next=probs)
            for k, name, w, v, probs in ROUTES
        ],
        "reward": [[[float(x) for x in pair] for pair in row] for row in table],
        "training": {"per_state": per_state, "seed": seed, "counts": estimates},
        "policy": pack(agent),
        "reference": pack(optimal),
        "margin": pack({k: float(v) for k, v in margins.items()}),
        "values": {
            "classical": float(evaluate(table, classical, law)),
            "greedy": float(evaluate(table, greedy, law)),
            "fitted": float(evaluate(table, agent, law)),
            "optimal": float(reference),
        },
    }
