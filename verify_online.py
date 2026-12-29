#!/usr/bin/env python3
"""Independent delayed-learning audit.

The learner maintains conditional response probabilities. This file instead
recomputes normalizing constants from per-context integer signed counts.
The two day boundaries leave whole settlement blocks unused at fitting.
"""

import itertools
import math
from collections import Counter
from functools import lru_cache

from verify import require
from verify_lab import read

ETA = 0.5
BASE = 1 - math.exp(-ETA)
FAMILIES = ("class", "private", "delayed", "last_pair", "second_phase", "epoch")


def close(x, y):
    require(math.isclose(x, y, rel_tol=1e-9, abs_tol=2e-7), f"disagree {x} {y}")


def route(signs):
    """Cartesian row responses in Gray order to retain the tie convention."""
    k = len(signs)
    best = -1
    for a in range(1 << (k - 1)):
        order = (a ^ (a >> 1)) * 2
        left = [1 - 2 * ((order >> i) & 1) for i in range(k)]
        dot = [sum(w * x for w, x in zip(row, left)) for row in zip(*signs)]
        total = sum(map(abs, dot))
        if total > best:
            solution = left, [1 if x >= 0 else -1 for x in dot]
            best = total
    return solution


def policies(traffic):
    def pooled(k):
        m = [[0] * k for _ in range(k)]
        for g in traffic:
            for i, row in enumerate(g):
                for j, w in enumerate(row):
                    m[k * i // 6][k * j // 6] += w
        return m

    general = pooled(6)
    coarse = [[v for x in a for v in (x, x)] for a in route(pooled(3))]
    yield "class only", [coarse] * 16
    yield "local memory", [route(general)] * 16
    size = sum(abs(w) for row in general for w in row)
    smooth = []
    raw = []
    for m in traffic:
        matrix = [[size * m[i][j] + 64 * general[i][j] for j in range(6)] for i in range(6)]
        smooth.append(route(matrix))
        raw.append(route(m) if any(any(r) for r in m) else coarse)
    yield "history + prior", smooth
    yield "shared history", raw


def signed(x, y, patch):
    bit = 1 if x // 2 != y // 2 else -1
    return -bit if (x // 2, y // 2) == patch else bit


def freeze(blocks, allow):
    family = [None] + list(itertools.product(range(3), repeat=2)) if allow else [None]
    top = None
    for patch in family:
        grid = [[[0] * 6 for _ in range(6)] for _ in range(16)]
        for batch in blocks[:6]:
            for g, x, y, n in batch:
                if max(x, y) < 6:
                    grid[g][x][y] += n * signed(x, y, patch)
        for kind, manual in policies(grid):
            miss = sum(
                n
                for batch in blocks[7:9]
                for g, x, y, n in batch
                if max(x, y) < 6 and manual[g][0][x] * manual[g][1][y] != signed(x, y, patch)
            )
            if top is None or miss < top[0]:
                top = (miss, patch, kind, manual)
    return top


@lru_cache(None)
def term(n):
    t = ETA * abs(n) / 2
    return t + math.log1p(math.exp(-2 * t)) - math.log(2)


def logsum(xs):
    h = max(xs)
    return h + math.log(math.fsum(math.exp(x - h) for x in xs))


class Partition:
    def __init__(self, k):
        self.k = k
        self.logZ = 0.0
        self.n = 0
        self.best = 0
        self.rows = [(1,) + a for a in itertools.product((-1, 1), repeat=k - 1)]
        self.tallies = [[0] * k for _ in self.rows]

    def extend(self, i, j, sign, commit):
        # Sum out the second party analytically via cosh. No logits,
        # clipped probabilities, candidate tables or scores from the learner.
        adjusted = []
        best = 0
        i = i * self.k // 6
        j = j * self.k // 6
        for row, kk in zip(self.rows, self.tallies):
            new = kk[j] + row[i] * sign
            original = kk[j]
            kk[j] = new
            adjusted.append(sum(map(term, kk)))
            if commit:
                best = max(best, sum(map(abs, kk)))
            else:
                kk[j] = original
        nxt = -(self.n + 1) * ETA / 2 + logsum(adjusted) - math.log(len(self.rows))
        diff = nxt - self.logZ
        if commit:
            self.n += 1
            self.logZ = nxt
            self.best = (self.n - best) // 2
        return diff


def audit(name, trace, all_rows, record, swapped):
    blocks = trace["blocks"]
    horizon = trace["windows"]
    require(len(blocks) == 14 and trace["lag"] == 3 and trace["frame_ms"] == 100, "benchmark clock")
    require(
        trace["delay_ms"] == 230
        and trace["deadline_ms"] == 4
        and record["late_update"] is False
        and record["protocol"] == "delayed exponential weights",
        "delay or protocol",
    )
    start = (10 * horizon + 13) // 14
    misses, patch, kind, manual = freeze(blocks, swapped)
    label = "as built" if patch is None else f"{patch[0] + 1},{patch[1] + 1}"
    require(
        (label, kind, misses, start, ETA, 3)
        == (
            record["patch"],
            record["policy"],
            record["validation_misses"],
            record["test_from"],
            record["eta"],
            record["lag"],
        ),
        "selection drift",
    )
    rows = [row for row in all_rows if row[0] >= start]
    prior = [math.log(0.5)] + [math.log(0.5 / 6)] * 6
    hist = {}
    all_keys = []
    delay = 0
    pointer = 0
    byblock = Counter()
    loss = [0.0] * 7

    def feedback(k):
        _, g, x, y = rows[k]
        s = signed(x, y, patch)
        prior[0] -= ETA * int(manual[g][0][x] * manual[g][1][y] != s)
        for arm, key in enumerate(all_keys[k], 1):
            prior[arm] += hist[key].extend(x, y, s, True)

    for index, (t, g, x, y) in enumerate(rows):
        while pointer < index and rows[pointer][0] + 3 <= t:
            feedback(pointer)
            pointer += 1
        delay += index - pointer
        pair = 9 if not pointer else 3 * (rows[pointer - 1][2] // 2) + rows[pointer - 1][3] // 2
        keys = list(enumerate((0, 0, g, pair, t % 10, t // 36000)))
        all_keys.append(keys)
        s = signed(x, y, patch)
        increments = [-ETA * int(manual[g][0][x] * manual[g][1][y] != s)]
        for key in keys:
            if key not in hist:
                hist[key] = Partition(6 if key[0] else 3)
            increments.append(hist[key].extend(x, y, s, False))
        for k, d in enumerate(increments):
            loss[k] += -math.expm1(d) / BASE
        expected = (
            -math.expm1(logsum([u + v for u, v in zip(prior, increments)]) - logsum(prior)) / BASE
        )
        byblock[str(t * 14 // horizon)] += expected
    for k in range(pointer, len(rows)):
        feedback(k)
    require(record["unsettled_pairs"] == delay and record["paired"] == len(rows), "lag accounting")
    answer = sum(byblock.values())
    close(answer, record["misses"])
    close(record["frozen"], loss[0])
    close(loss[0] - answer, record["saved"])
    require(set(record["blocks"]) == set(byblock), "block keys")
    for b, v in byblock.items():
        close(v, record["blocks"][b])
    bounds = []
    for index, arm in enumerate(("frozen", *FAMILIES)):
        r = record["arms"][arm]
        close(loss[index], r["loss"])
        hit = [v for (f, _), v in hist.items() if f == index - 1]
        bits = sum(2 * v.k - 1 for v in hit)
        hindsight = sum(v.best for v in hit) if index else int(loss[0])
        require(
            r["best"] == hindsight and r["bits"] == bits and r["contexts"] == (len(hit) or 1), "manual"
        )
        complexity = bits * math.log(2) + math.log(12 if index else 2)
        plus = (complexity + ETA * hindsight) / ETA + ETA * len(rows) / 8
        bound = min(len(rows), min(plus, (complexity + ETA * hindsight) / BASE) + ETA * delay / 4)
        close(bound, r["guarantee"])
        close(math.exp(prior[index] - logsum(prior)), record["final_weights"][arm])
        bounds.append(bound)
    close(min(bounds), record["guarantee"])
    require(answer <= min(bounds) + 1e-7 and record["pairs_used"] == 0, "guarantee")
    print(
        f"{name} {label}: {loss[0]:.0f} frozen, {answer:.6f} online, bound {min(bounds):.5f}",
        flush=True,
    )


def inputs(name):
    trace = read("data/" + name + "-windows.json")
    rows = read("data/" + name + "-pairs.json")
    expected = {
        (b, g, x, y): w
        for b, block in enumerate(trace["blocks"])
        for g, x, y, w in block
        if x < 6 and y < 6
    }
    observed = Counter((t * 14 // trace["windows"], g, x, y) for t, g, x, y in rows)
    require(expected == observed, "chronology does not reproduce aggregate")
    known = {}
    previous = -1
    announcements = {tick - 3: divmod(code, 4) for tick, code, _, _ in rows}
    for t, g, x, y in rows:
        if t - 1 in announcements:
            a, b = announcements[t - 1]
            require((x % 2, y % 2) == (int(a != 3), int(b != 3)), "delayed busy flag")
        require(previous < t < trace["windows"], "time order")
        require((t - 1 in known) == bool(x % 2 and y % 2), "previous busy")
        require((g if g // 4 < 3 and g % 4 < 3 else None) == known.get(t - 3), "announcement")
        known[t] = 4 * (x // 2) + y // 2
        previous = t
    return trace, rows


if __name__ == "__main__":
    out = read("results/online.json")
    for key in ("llm", "azure"):
        data, rows = inputs(key)
        for patch in (False, True):
            audit(key, data, rows, out[key + ("_swapped" if patch else "_fixed")], patch)
