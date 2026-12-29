"""Streaming classical baseline with genuinely delayed labels.

One posterior covers static and delayed-context routing rules. A compact
factorization integrates over all private response tables without sampling
at evaluation. Deployment uses a shared random tape independent of traffic.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from itertools import product
from math import exp, fsum, log, log1p

from .dispatch import DEFAULT_FABRIC, alternatives, best_local, group, local_cost, merge
from .trace import validate

RATE = 0.5
FAMILIES = ("class", "private", "delayed", "last_pair", "second_phase", "epoch")
TAPES = {k: tuple((1,) + suffix for suffix in product((1, -1), repeat=k - 1)) for k in (3, 6)}
# Log-weight updates and probability of choosing the wrong sign at a column.
# Beyond 80 counts the correction is immaterial at double precision.
LIMIT = 80
BAD = {n: 1 / (1 + exp(RATE * n)) for n in range(-LIMIT, LIMIT + 1)}
LOGSTEP = {n: log1p((exp(-RATE) - 1) * p) for n, p in BAD.items()}


def _index(n):
    return LIMIT if n > LIMIT else -LIMIT if n < -LIMIT else n


def _prob(logweights):
    top = max(logweights)
    w = [exp(a - top) for a in logweights]
    z = fsum(w)
    return [v / z for v in w]


def _pick(prob, u):
    for i, w in enumerate(prob):
        u -= w
        if u < 0:
            return i
    return len(prob) - 1


@dataclass(frozen=True)
class Distribution:
    rows: tuple
    cols: tuple
    prob: tuple
    step: int

    def loss(self, i, j, target):
        """Referee-only integration after the two local rules are fixed."""
        x, y = i // self.step, j // self.step
        return fsum(
            p * BAD[_index(target * a[x] * b[y])] for a, b, p in zip(self.rows, self.cols, self.prob)
        )

    def sample(self, tape):
        index = _pick(self.prob, tape[1])
        a, b = self.rows[index], self.cols[index]
        right = tuple(1 if u < BAD[_index(-v)] else -1 for u, v in zip(tape[2:], b))
        return tuple(tuple(bit for bit in side for _ in range(self.step)) for side in (a, right))


class Bank:
    """Exponential weights on 2**(2k-1) tables for a single public context.

    Fix the first A sign by the global symmetry. Conditional on A's table,
    each of B's signs has an independent posterior. Only one column changes
    after a collision opportunity. Signs in each tally favor one B response.
    """

    def __init__(self, k):
        self.rows = TAPES[k]
        self.cols = [[0] * k for _ in self.rows]
        self.log_mass = [0.0] * len(self.rows)
        self.prob = [1 / len(self.rows)] * len(self.rows)
        self.n = 0
        self.decisions = None
        self.step = 6 // k
        self.bits = 2 * k - 1

    def snapshot(self):
        if self.decisions is None:
            self.decisions = Distribution(
                self.rows, tuple(map(tuple, self.cols)), tuple(self.prob), self.step
            )
        return self.decisions

    def update(self, i, j, target):
        self.decisions = None
        x, y = i // self.step, j // self.step
        for index, (left, tally) in enumerate(zip(self.rows, self.cols)):
            sign = target * left[x]
            self.log_mass[index] += LOGSTEP[_index(sign * tally[y])]
            tally[y] += sign
        self.prob = _prob(self.log_mass)
        self.n += 1

    def best(self):
        return (self.n - max(sum(map(abs, row)) for row in self.cols)) // 2


@dataclass(frozen=True)
class Offer:
    tick: int
    code: int
    keys: tuple
    weights: tuple
    tables: tuple
    fixed: tuple

    def draw(self, tape):
        """Call before observing either side's current type, once per window."""
        if len(tape) != 8 or any(type(u) not in [float, int] or not 0 <= u < 1 for u in tape):
            raise ValueError("use eight independent shared uniforms per public frame")
        chosen = _pick(self.weights, tape[0])
        if not chosen:
            return self.fixed
        return self.tables[chosen - 1].sample(tape)

    def losses(self, i, j, sign):
        return (
            int(self.fixed[0][i] * self.fixed[1][j] != sign),
            *(b.loss(i, j, sign) for b in self.tables),
        )


def route(side_table, own_class, was_busy):
    """Local runtime sees a six-sign table, own head class and own busy bit."""
    if (
        type(own_class) is not int
        or own_class not in (0, 1, 2)
        or type(was_busy) is not bool
        or len(side_table) != 6
        or any(type(i) is not int or i not in (-1, 1) for i in side_table)
    ):
        raise ValueError("invalid local table or observation")
    return side_table[2 * own_class + int(was_busy)]


class Controller:
    """Public-state protocol. Both stations run the same deterministic updates.

    Call offer for every public frame in deployment. Draw the table immediately,
    before any feedback update. For replay, frames without two launches have
    zero loss for every table. Their unused draws integrate out.
    """

    def __init__(self, mesh, frozen, frame_ms, lag):
        if type(lag) is not int or lag < 1 or type(frame_ms) is not int or frame_ms < 1:
            raise ValueError("positive frame and lag required")
        self.mesh = tuple(map(tuple, mesh))
        self.frozen = tuple((tuple(a), tuple(b)) for a, b in frozen)
        self.lag = lag
        self.frame_ms = frame_ms
        self.tick = -1
        self.latest = -1
        self.known_at = -1
        self.archive = {}
        self.last_class = 9
        self.banks = {}
        self.log_weights = [log(0.5)] + [log(0.5 / len(FAMILIES))] * len(FAMILIES)
        self.prob = _prob(self.log_weights)

    def _bank(self, index, key):
        actual = index, key
        if actual not in self.banks:
            self.banks[actual] = Bank(3 if index == 0 else 6)
        return self.banks[actual]

    def offer(self, tick, public):
        if (
            type(tick) is not int
            or type(public) is not int
            or tick <= self.tick
            or tick < self.known_at
            or tick < 0
            or public not in range(16)
        ):
            raise ValueError("invalid public clock or delayed announcement")
        self.tick = tick
        ms = tick * self.frame_ms
        keys = (0, 0, public, self.last_class, (ms % 1000) // 100, ms // 3600000)
        while self.archive:
            old = next(iter(self.archive))
            if old + self.lag > tick:
                break
            self.archive.pop(old)
        self.archive[tick] = keys
        tables = tuple(self._bank(f, k).snapshot() for f, k in enumerate(keys))
        return Offer(tick, public, keys, tuple(self.prob), tables, self.frozen[public])

    def reveal(self, now, tick, public, keys, i, j):
        """Process one settled simultaneous pair, once and in timeline order."""
        if (
            not all(type(x) is int for x in (now, tick, public, i, j))
            or not self.latest < tick <= now - self.lag
            or now <= self.tick
            or now < self.known_at
            or public not in range(16)
            or i not in range(6)
            or j not in range(6)
        ):
            raise ValueError("premature, duplicate or malformed feedback")
        if (
            self.archive.get(tick) != keys
            or len(keys) != len(FAMILIES)
            or any((f, k) not in self.banks for f, k in enumerate(keys))
            or keys[2] != public
        ):
            raise ValueError("unknown archived public state")
        self.archive.pop(tick)
        self.known_at = now
        sign = self.mesh[i // 2][j // 2]
        a, b = self.frozen[public]
        self.log_weights[0] -= RATE * int(a[i] * b[j] != sign)
        for f, k in enumerate(keys):
            bank = self.banks[f, k]
            # Recompute immediately before the label update. Other feedback
            # may have arrived since this event's prediction was made.
            self.log_weights[f + 1] += log1p((exp(-RATE) - 1) * bank.snapshot().loss(i, j, sign))
            bank.update(i, j, sign)
        self.prob = _prob(self.log_weights)
        self.latest = tick
        self.last_class = (i // 2) * 3 + (j // 2)


def timeline(trace):
    validate(trace)
    expected = Counter()
    for n, block in enumerate(trace["blocks"]):
        for g, i, j, w in block:
            if max(i, j) < 6:
                expected[n, g, i, j] += w
    previous = -1
    seen = {}
    flags = {}
    actual = Counter()
    for t, g, i, j in trace["pairs"]:
        if (
            not all(type(v) is int for v in (t, g, i, j))
            or not previous < t < trace["windows"]
            or not 0 <= g < 16
            or not 0 <= i < 6
            or not 0 <= j < 6
        ):
            raise ValueError("malformed or reordered partner timeline")
        previous = t
        prior = t - trace["lag"]
        code_a, code_b = divmod(g, 4)
        paired_before = code_a < 3 and code_b < 3
        if (
            (prior < 0 and g != 15)
            or (prior in seen) != paired_before
            or (paired_before and seen[prior] != g)
        ):
            raise ValueError("historical announcement disagrees with the timeline")
        if (t - 1 in seen) != (i % 2 == 1 and j % 2 == 1):
            raise ValueError("private busy bits disagree with the preceding pair")
        if trace["lag"] == 1 and ((i % 2 == 1) != (code_a < 3) or (j % 2 == 1) != (code_b < 3)):
            raise ValueError("busy bits disagree with the public announcement")
        # A later coactive row can independently reveal one side's
        # previous-busy bit even if the previous frame was unpaired.
        if prior in flags and flags[prior] != (code_a < 3, code_b < 3):
            raise ValueError("announcement contradicts a previous busy flag")
        flags[t - 1] = (bool(i % 2), bool(j % 2))
        seen[t] = 4 * (i // 2) + j // 2
        actual[t * len(trace["blocks"]) // trace["windows"], g, i, j] += 1
    if actual != expected:
        raise ValueError("the chronological rows disagree with the paired counts")


def prior(trace, fabric=DEFAULT_FABRIC, allow_patch=True):
    """Freeze a policy and physical topology before any test messages.

    Leave an entire block for settlement and installation before each cut.
    """
    blocks = trace["blocks"]
    n = len(blocks)
    a = n // 2
    b = max(a + 1, min(n - 1, 5 * n // 7))
    first = (b * trace["windows"] + n - 1) // n
    if a <= 1 or b - a <= 1 or trace["windows"] // n < trace["lag"]:
        raise ValueError("need a spare block for each settlement gap")
    fit = merge(blocks[: a - 1])
    val = merge(blocks[a : b - 1])
    if not all(any(max(i, j) < 6 and w for (_, i, j), w in seq.items()) for seq in (fit, val)):
        raise ValueError("need simultaneous launches in settled training and validation")
    options = list(alternatives(fabric))
    best = None
    for name, mesh in options if allow_patch else options[:1]:
        fm, _ = group(fit, mesh)
        vm, _ = group(val, mesh)
        for kind in ("class only", "local memory", "history + prior", "shared history"):
            table = best_local(fm, kind)
            miss = local_cost(vm, table)
            if best is None or miss < best[0]:
                best = (miss, name, mesh, kind, tuple((tuple(a), tuple(b)) for a, b in table))
    return first, best


def guarantee(mistakes, complexity, delay_pairs, n):
    """Two valid bounds on expected cumulative misses for the same policy."""
    additive = mistakes + complexity / RATE + RATE * n / 8
    small_loss = (RATE * mistakes + complexity) / (1 - exp(-RATE))
    return min(n, min(additive, small_loss) + RATE * delay_pairs / 4)


def online(trace, fabric=DEFAULT_FABRIC, allow_patch=True, *, record=False):
    """Prequential evaluation. Only the referee has the two current types."""
    timeline(trace)
    list(alternatives(fabric))
    lag = trace["lag"]
    if trace["delay_ms"] * 1000 + 500 <= trace["deadline_ms"] * 1000:
        return dict(
            protocol="current-message",
            misses=0,
            pairs_used=0,
            instruction="A sends its class and chooses +1. B chooses the sign at that cell.",
        )
    first, (validation, name, mesh, kind, table) = prior(trace, fabric, allow_patch)
    c = Controller(mesh, table, trace["frame_ms"], lag)
    pending = deque()
    loss = default = delays = n = 0
    arms = [0.0] * len(FAMILIES)
    logs = []
    by_block = Counter()
    for t, g, i, j in trace["pairs"]:
        if t < first:
            continue
        while pending and pending[0][0] + lag <= t:
            c.reveal(t, *pending.popleft())
        decision = c.offer(t, g)
        # This is the only lookup of current private types for evaluation.
        # The outcome affects no future decision until its label is revealed.
        costs = decision.losses(i, j, mesh[i // 2][j // 2])
        expected = fsum(a * b for a, b in zip(costs, decision.weights))
        loss += expected
        default += costs[0]
        for k, item in enumerate(costs[1:]):
            arms[k] += item
        by_block[t * len(trace["blocks"]) // trace["windows"]] += expected
        delays += len(pending)
        pending.append((t, g, decision.keys, i, j))
        if record:
            logs.append(
                dict(
                    tick=t,
                    context=decision.keys,
                    weights=decision.weights,
                    probabilities=costs,
                    expected_miss=expected,
                )
            )
        n += 1
    if not n:
        raise ValueError("empty holdout")
    while pending:
        c.reveal(trace["windows"] + lag, *pending.popleft())
    rival = {
        "frozen": dict(
            best=default,
            loss=default,
            bits=0,
            contexts=1,
            guarantee=guarantee(default, log(2), delays, n),
        )
    }
    for index, arm in enumerate(FAMILIES):
        visited = [b for (f, _), b in c.banks.items() if f == index and b.n]
        hindsight = sum(b.best() for b in visited)
        bits = sum(b.bits for b in visited)
        cost = log(2 * len(FAMILIES)) + bits * log(2)
        rival[arm] = dict(
            best=hindsight,
            loss=arms[index],
            bits=bits,
            contexts=len(visited),
            guarantee=guarantee(hindsight, cost, delays, n),
        )
    upper = min(r["guarantee"] for r in rival.values())
    if loss > upper + 1e-7:
        raise ArithmeticError("regret bound violated")
    r = dict(
        protocol="delayed exponential weights",
        test_from=first,
        lag=lag,
        late_update=(trace["delay_ms"] - (lag - 1) * trace["frame_ms"]) * 1000 + 500
        <= trace["deadline_ms"] * 1000,
        patch=name,
        policy=kind,
        validation_misses=validation,
        paired=n,
        eta=RATE,
        pairs_used=0,
        unsettled_pairs=delays,
        frozen=default,
        misses=loss,
        saved=default - loss,
        guarantee=upper,
        arms=rival,
        final_weights=dict(zip(("frozen", *FAMILIES), c.prob)),
        blocks={str(b): v for b, v in sorted(by_block.items())},
    )
    if record:
        r["events"] = logs
    return r
