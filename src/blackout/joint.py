"""Price and measure the disagreement between two commuting Pauli strings.

This is one entangling *readout* per fresh copy, never an assumption that
the source has been cloned. The bid for local instruments is a separate
nominal, fresh-start benchmark. See docs/joint.md for its precise scope.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, replace
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import cached_property, lru_cache

import numpy as np

from ._binomial import design, witness_level
from ._confidence import payment
from ._discord import COIN, CountRule, count_rule
from ._io import fingerprint, label, real, strict, whole, write
from ._matched import Bracket, MatchedRule, design_matched
from ._matched import passed as matched_passed
from .circuits import Circuit, locals_of, parse, word_name
from .experiment import _histogram, outward
from .shadows import Coverage


def _combine(terms, n):
    """Product of the unsigned words and locations of local conflicts."""
    (x, z), (a, b) = (parse(w, n) for w, _ in terms)
    bits = (x & b) ^ (z & a)
    if not bits or bits.bit_count() % 2:
        raise ValueError("Need commuting words with at least two locally incompatible axes")
    phase = (
        (x & z).bit_count()
        + (a & b).bit_count()
        + 2 * (z & a).bit_count()
        - ((x ^ a) & (z ^ b)).bit_count()
    )
    places = tuple(j for j, _ in locals_of((bits, 0)))
    return (x ^ a, z ^ b), (1 if phase % 4 == 0 else -1), places


def _readout(n, terms, pairs):
    """Local frames turn the two strings into XX and ZZ on each pair."""
    _, _, conflicts = _combine(terms, n)
    if any(len(pair) != 2 for pair in pairs) or sorted(
        whole(i, "site", 0, n - 1) for pair in pairs for i in pair
    ) != list(conflicts):
        raise ValueError("Pair every conflicting site exactly once")
    a, b = [dict(locals_of(parse(w, n))) for w, _ in terms]
    ctrl = Circuit(n)
    left, right = [], []
    for i in sorted(a.keys() | b.keys()):
        x, y = a.get(i), b.get(i)
        if x and y and x != y:
            if x == "Z":
                ctrl.h(i)
            elif x == "Y":
                ctrl.rz(i, -math.pi / 2)
            if (x, y) == ("X", "Y"):
                ctrl.rx(i, math.pi / 2)
            elif (x, y) in (("Y", "X"), ("Z", "Y")):
                ctrl.rx(i, -math.pi / 2)
            continue
        if x:
            left.append(i)
        if y:
            right.append(i)
        if (x or y) == "X":
            ctrl.h(i)
        elif (x or y) == "Y":
            ctrl.rx(i, math.pi / 2)
    for i, j in pairs:
        ctrl.cx(i, j).h(i)
        left.append(i)
        right.append(j)
    return ctrl, (tuple(sorted(left)), tuple(sorted(right)))


def _margin(terms, cells):
    """The four cells are ++,+-,-+,-- for the *unsigned* words."""
    peak = 2 * int(terms[0][1] < 0) + int(terms[1][1] < 0)
    return cells[peak], cells[3 - peak]


def _fit(a, b, c, level, miss):
    """Minimize a sufficient cap, not an estimate of the expected stop.

    At each inverse moment s, the worst log moment is attained at (b,c).
    The denominator is absorbed by the stake u = lambda/(1+lambda*a).
    The resulting moment is convex in u. Search a fixed s grid. The
    independent checker only needs the winning s, lambda and cap.
    """
    if not 0 <= a < b <= c <= 1 or b - a < 1e-7:
        return None
    s = np.geomspace(0.002, 24, 128)
    p, m = (c + b) / 2, (c - b) / 2
    left = np.zeros_like(s)
    right = np.full_like(s, 0.999999 / (1 + 0.999999 * a))
    for _ in range(48):
        u = (left + right) / 2
        delta = (
            p * (1 - a) * (1 + (1 - a) * u) ** (-s - 1)
            - m * (1 + a) * (1 - (1 + a) * u) ** (-s - 1)
            - (1 - c) * a * (1 - a * u) ** (-s - 1)
        )
        left = np.where(delta > 0, u, left)
        right = np.where(delta > 0, right, u)
    lam = left / (1 - a * left)
    moment = s * np.log1p(lam * a) + np.log1p(
        p * np.expm1(-s * np.log1p(lam)) + m * np.expm1(-s * np.log1p(-lam))
    )
    # Round estimates up conservatively. Decimal arithmetic recomputes the
    # probability bound independently before any measurement can start.
    price = np.full_like(s, np.inf)
    good = (lam > 1e-12) & (moment < -1e-12)
    price[good] = (s[good] * (math.log(1 / level) + 1e-6) + math.log(1 / miss) + 1e-7) / (
        -moment[good] - 1e-13
    )
    j = int(np.argmin(price))
    if price[j] > 10**7:
        return None
    return math.ceil(float(price[j])), float(lam[j]), float(s[j])


@dataclass(frozen=True)
class _Balance:
    target: float
    guard: float


def _account(t, level):
    return t, math.log1p(t), math.log1p(-t), math.log(level), level


@lru_cache(maxsize=256)
def _exact_logs(account):
    t = Decimal(account[0])
    return (1 + t).ln(), (1 - t).ln(), Decimal(account[-1]).ln()


@dataclass(frozen=True)
class JointBatch:
    source: str
    ledger: str
    round: int
    wires: int
    shots: int
    calibration_shots: int
    tv: float
    alpha: float
    terms: tuple
    pairs: tuple
    query: str
    stake: float | None
    threshold: float
    rule: CountRule | MatchedRule | None
    coin: int | None = None
    sampling: str | None = None
    adaptive: _Balance | None = None

    @property
    def proposed(self):
        """The immutable description before drawing a fresh tie-breaking coin."""
        return replace(self, coin=None, sampling=None)

    def require_assignment(self):
        if self.adaptive is not None:
            if (
                self.rule is not None
                or not 0 < self.adaptive.guard <= self.alpha / 2
                or self.adaptive.guard / 16 <= 0
                or not self.threshold < self.adaptive.target <= 1
            ):
                raise ValueError("Invalid joint stopping contract")
        if self.rule is None:
            if self.sampling != "sequential" or self.coin is not None:
                raise ValueError("Start the joint test before issuing a job")
        elif self.sampling not in ("simulation", "independent") or self.coin is None:
            raise ValueError("Start the joint test before issuing a job")

    def check_question(self, q):
        if q.margin == q.offset and len(q.terms) == 2:
            (u, a), (v, b) = q.terms
            if (
                abs(a) == abs(b) > 0
                and self.terms == ((u, math.copysign(0.5, a)), (v, math.copysign(0.5, b)))
                and self.threshold == outward(Fraction(q.approximation) / (2 * abs(Fraction(a))), True)
            ):
                return
        raise ValueError("Joint readout does not measure the pending question")

    @cached_property
    def _masks(self):
        return tuple(sum(1 << j for j in sites) for sites in self.columns)

    def cells(self, counts):
        left, right = self._masks
        table = [0, 0, 0, 0]
        for key, num in counts.items():
            z = int(key, 2)
            idx = 2 * ((z & left).bit_count() & 1) + ((z & right).bit_count() & 1)
            table[idx] += num
        return table

    @cached_property
    def _accounts(self):
        if self.adaptive is None:
            return (_account(self.stake, self.alpha),), ()
        # Each direction has its own allowance. Half of the approval
        # risk goes to the arm with a verified hard cap.
        stakes = (0.999999, 0.875, 0.75, *(2.0**-k for k in range(1, 14)))
        lower = (_account(self.stake, self.alpha / 4), *(_account(t, self.alpha / 64) for t in stakes))
        upper = tuple(_account(t, self.adaptive.guard / 16) for t in stakes)
        return lower, upper

    def _floor(self, accounts, plus, minus, n):
        # Only the selection uses binary floats. Recompute the chosen
        # account in extended precision before accepting a bound.
        def rank(item):
            t, up, down, charge, _ = item
            return math.expm1((plus * up + minus * down + charge) / n) / t

        stake, _, _, _, _ = best = max(accounts, key=rank)
        with localcontext() as ctx:
            ctx.prec = 48
            pos, neg, budget = _exact_logs(best)
            log = plus * pos + minus * neg + budget - Decimal("1e-8")
            cutoff = ((log / n).exp() - 1) / Decimal(stake) - 2 * Decimal(self.tv)
            return max(-1.0, math.nextafter(float(cutoff), -math.inf))

    def bounds(self, cells, attempts, lost):
        self.require_assignment()
        plus, minus = _margin(self.terms, cells)
        if isinstance(self.rule, MatchedRule):
            approve = (
                attempts == self.shots
                and not lost
                and matched_passed(plus, minus, attempts, self.coin, self.alpha, self.rule, self.tv)
            )
            return (self.rule.floor if approve else -1.0), 1.0
        if self.rule is not None:
            rule = self.rule
            complete = attempts == self.shots and not (minus or lost)
            passed = plus > rule.critical or plus == rule.critical and self.coin < rule.tie
            return (rule.floor if complete and passed else -1.0), 1.0

        paid, reverse = self._accounts
        lower = self._floor(paid, plus, minus + lost, attempts)
        upper = -self._floor(reverse, minus, plus + lost, attempts) if reverse else 1.0
        return lower, upper

    @property
    def stopping(self):
        return -self.threshold, self.threshold

    @property
    def cost(self):
        return self.shots + self.calibration_shots

    @property
    def basis(self):
        raise ValueError("A joint readout requires job.circuit() or job.qasm(), not a product basis")

    def circuit(self):
        return _readout(self.wires, self.terms, self.pairs)[0]

    def qasm(self):
        return self.circuit().qasm()

    @cached_property
    def columns(self):
        return _readout(self.wires, self.terms, self.pairs)[1]

    def _fields(self):
        fields = asdict(self)
        if not self.adaptive:
            fields.pop("adaptive")
        return dict(
            format="blackout.joint-batch/1",
            **fields,
            circuit=self.circuit().serialize(),
            columns=[list(x) for x in self.columns],
        )

    @cached_property
    def token(self):
        return fingerprint(self._fields())

    def dump(self):
        obj = self._fields()
        return {
            **obj,
            "terms": [list(t) for t in self.terms],
            "pairs": [list(p) for p in self.pairs],
            ("sha256" if self.sampling is None else "token"): self.token,
        }

    @classmethod
    def from_dict(cls, doc, wires):
        identity = "sha256" if doc["sampling"] is None else "token"
        keys = [identity, "format", "columns", "circuit", *cls.__dataclass_fields__]
        if "adaptive" not in doc:
            keys.remove("adaptive")
        strict(doc, keys)
        terms = tuple((w, real(v)) for w, v in doc["terms"])
        if (
            doc["wires"] != wires
            or len(terms) != 2
            or any(abs(v) != 0.5 or word_name(parse(w, wires)) != w for w, v in terms)
        ):
            raise ValueError("Invalid joint score")
        batch = cls(
            label(doc["source"]),
            label(doc["ledger"]),
            whole(doc["round"], "round", 1),
            wires,
            whole(doc["shots"], "attempts", 1, 10**7),
            whole(doc["calibration_shots"]),
            real(doc["tv"], "tv", 0, 1),
            real(doc["alpha"], "alpha", 1e-100, 0.5),
            terms,
            tuple(tuple(x) for x in doc["pairs"]),
            label(doc["query"]),
            real(doc["stake"], "stake", 1e-12, 0.9999999) if doc["rule"] is None else None,
            real(doc["threshold"], "threshold", 0, 1),
            None
            if doc["rule"] is None
            else MatchedRule(**doc["rule"])
            if set(doc["rule"]) == {"floor"}
            else CountRule(**strict(doc["rule"], CountRule.__dataclass_fields__)),
            None
            if doc["coin"] is None
            else whole(
                doc["coin"],
                "tie breaker",
                0,
                (COIN**3 if doc["rule"] and set(doc["rule"]) == {"floor"} else COIN) - 1,
            ),
            doc["sampling"],
            _Balance(**strict(doc["adaptive"], _Balance.__dataclass_fields__))
            if "adaptive" in doc
            else None,
        )
        if fingerprint(doc) != fingerprint(batch.dump()):
            raise ValueError("Joint measurement changed")
        if isinstance(batch.rule, MatchedRule):
            from .audit import _matched_contract

            _matched_contract(doc)
        elif batch.rule is not None:
            from .audit import _count_contract

            _count_contract(doc)
        return batch

    def stream(self, *, chunk=64, width=None):
        from .stream import Stream

        return Stream(self, chunk=chunk, width=width)

    def collect(self, acquire, *, chunk=64, width=None, directory=None, stop=None):
        from .stream import collect

        return collect(self, acquire, chunk=chunk, width=width, directory=directory, stop=stop)

    def reply(self, counts, *, job, lost=0):
        self.require_assignment()
        return dict(
            format="blackout.joint-return/1",
            token=self.token,
            source=self.source,
            job=label(job, "job"),
            lost=lost,
            counts=_histogram(counts, self.wires, self.shots, lost),
        )


class JointReturn:
    """Keep only the two signed parities, their product and the paid test."""

    def __init__(self, batch, answer):
        from .stream import receipt

        self.batch = batch
        if answer["format"] == "blackout.stream-return/1":
            self.answer, counts, self.attempts = receipt(batch, answer["parts"])
            self.jobs = tuple(x["job"] for x in self.answer["parts"])
        else:
            self.answer = batch.reply(answer["counts"], job=answer["job"], lost=answer["lost"])
            self.jobs = (self.answer["job"],)
            counts, self.attempts = self.answer["counts"], batch.shots
        if fingerprint(answer) != fingerprint(self.answer):
            raise ValueError("Wrong joint readout or job")
        self.cells = batch.cells(counts)
        self.interval = batch.bounds(self.cells, self.attempts, answer["lost"])
        prod, phase, _ = _combine(batch.terms, batch.wires)
        p, q = (parse(w, batch.wires) for w, _ in batch.terms)
        a, b, c, d = self.cells
        self._values = {p: a + b - c - d, q: a - b + c - d, prod: phase * (a - b - c + d)}

    def parity(self, word):
        if word in self._values:
            return Coverage(self.attempts, self.answer["lost"], self._values[word])
        return Coverage(0, 0, 0)

    def increments(self, code):
        return [self._values[code]]

    def contract(self, anytime):
        return dict(
            joint=self.batch.dump(),
            cells=self.cells,
            floor=self.interval[0],
            **(dict(ceiling=self.interval[1]) if self.batch.adaptive else {}),
            shots=self.attempts,
            lost=self.answer["lost"],
            calibration=self.batch.calibration_shots,
            queries=len(self.jobs),
            cap=self.batch.shots,
        )

    def dump(self):
        return dict(batch=self.batch.dump(), reply=self.answer)


@dataclass(frozen=True)
class JointDesign:
    comparison: object
    gain: float
    miss: float
    disagreement: float
    condition: str
    batch: JointBatch
    exponent: float | None
    predecessor: tuple | None
    local: object
    cap: int
    matched: Bracket | None = None

    @property
    def affordable(self):
        return self.batch.shots <= self.cap and self.batch.cost <= self.comparison.costs["remaining"]

    @property
    def shots(self):
        return self.batch.shots

    @property
    def local_shots(self):
        return None if self.local is None else self.local.shots

    def dump(self):
        return dict(
            format="blackout.joint/1",
            comparison=self.comparison.dump(),
            gain=self.gain,
            miss=self.miss,
            disagreement=self.disagreement,
            condition=self.condition,
            batch=self.batch.dump(),
            exponent=self.exponent,
            predecessor=list(self.predecessor) if self.predecessor else None,
            local=None if self.local is None else asdict(self.local),
            cap=self.cap,
            affordable=self.affordable,
            **(dict(matched=self.matched.dump()) if self.matched else {}),
        )

    def mix(self, *, copies, gates):
        """Spend only part of a fixed batch on the paired measurement."""
        from .hybrid import mix

        return mix(self, copies, gates)

    def gate_budget(self, *, copies):
        """Bound the pairwise gate budget when only some copies allow a joint readout."""
        from ._gates import gate_budget

        return gate_budget(self, copies)

    def schedule(self, *, disagreement=None, chunk=None, overhead=0.0, entangler=0.0):
        """Bound mean job count and expected cost at a given disagreement ceiling."""
        from ._cost import schedule

        return schedule(
            self, disagreement=disagreement, chunk=chunk, overhead=overhead, entangler=entangler
        )

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)


def start(lab, plan, seed):
    if lab.pending is not None:
        if isinstance(lab.pending, JointBatch) and lab.pending.proposed.token == plan.batch.token:
            return lab._require_assignment(plan)
        raise ValueError("Finish the pending experiment first")
    if lab.ledger != plan.comparison.ledger:
        raise ValueError("Refresh the joint proposal")
    lab.verify(plan)
    if not plan.affordable:
        raise ValueError("Joint test exceeds the batch or study budget")
    ticket = plan.batch
    if ticket.rule is not None:
        if seed is not None:
            if lab.initial.provenance != "simulation":
                raise ValueError("A chosen seed is only for simulation")
            rng = random.Random(whole(seed, "simulation seed"))
            mode = "simulation"
        else:
            rng = random.SystemRandom()
            mode = "independent"
        ticket = replace(
            ticket,
            coin=rng.getrandbits(192 if isinstance(ticket.rule, MatchedRule) else 64),
            sampling=mode,
        )
    elif seed is not None:
        raise ValueError("No randomization in the sequential test")
    else:
        ticket = replace(ticket, sampling="sequential")
    return lab._commit_test(ticket, plan, plan.comparison.question)


@lru_cache(maxsize=256)
def _nominal_local(delta, level, miss):
    """An optional benchmark must itself meet both sides of its claim."""
    from .audit import _less_power, _rule_bound

    a, b = Fraction(1, 2), (1 + delta) / 2
    # Tighten the attaining rule only. The predecessor must still be
    # impossible at the full (potentially larger) binary allowance.
    test = design(a, b, witness_level(level), miss)
    if test is None:
        return None
    paid, required = Fraction(level), 1 - Fraction(miss)
    if (
        _rule_bound(test.shots, a, test.critical, test.tie, True) > paid
        or _rule_bound(test.shots, b, test.critical, test.tie, False) < required
    ):
        return None
    try:
        _less_power(test.shots - 1, a, b, test.prior, paid, required)
    except ValueError:
        # Rounded lattice rules can leave the predecessor unresolved.
        # A sufficient joint experiment does not need a local minimum.
        return None
    return test


def joint(
    lab,
    result,
    *,
    gain,
    miss=0.1,
    disagreement=None,
    pairs=None,
    sequential=False,
    adaptive=False,
    matched=False,
):
    """A conditional power quote for an explicit entangling instrument.

    An optional disagreement bound is a *power assumption only*. A bad
    prediction cannot make the approval test less conservative. With no
    assumption, use a measured bound or the entire physically possible range.
    """
    if not lab.anytime or lab.allowed is not None:
        raise ValueError("Joint measurements need anytime=True and no product-only menu")
    if result.ledger != lab.ledger:
        raise ValueError("Refresh the comparison before pricing")
    c = lab._view(result.question)[0]
    q = c.question
    if c.status != "unresolved" or len(q.terms) != 2 or q.margin != q.offset:
        return None
    (u, x), (v, y) = q.terms
    if abs(x) != abs(y):
        return None
    terms = ((u, math.copysign(0.5, x)), (v, math.copysign(0.5, y)))
    n = lab.initial.wires
    try:
        product, phase, places = _combine(terms, n)
    except ValueError:
        return None
    if pairs is None:
        pairs = zip(places[::2], places[1::2], strict=True)
    pairs = tuple(tuple(z) for z in pairs)
    _readout(n, terms, pairs)
    gain = real(gain, "gain", 0, 1e100)
    miss = real(miss, "miss", 1e-12, 0.5)
    if not gain:
        raise ValueError("Use a positive gain")
    condition = "assumed"
    if disagreement is None:
        disagreement = 1.0
        condition = "unrestricted"
        name = word_name(product)
        for row in c.proof["constraints"]:
            if row["kind"] == "parity" and row["word"] == name:
                sign = -phase if (x > 0) == (y > 0) else phase
                low = Fraction(row["lower"] if sign > 0 else -row["upper"])
                bound = outward((1 - low) / 2, True)
                if bound < disagreement:
                    disagreement = bound
                    condition = "measured"
    r = real(disagreement, "disagreement", 0, 1)
    scale = 2 * abs(Fraction(x))
    delta = Fraction(gain) / scale
    err = Fraction(q.approximation) / scale
    tv = Fraction(lab.tv)
    if not 0 < delta <= r or err >= 1:
        return None
    t = 1 + len(lab._history)
    level = payment(lab._fresh_alpha, t)
    if type(sequential) is not bool or type(adaptive) is not bool:
        raise ValueError("Supply booleans for sequential and adaptive")
    if type(matched) is not bool or matched and (adaptive or sequential):
        raise ValueError("The matched readout requires a single fixed return")
    count = (
        None
        if sequential or adaptive or matched
        else count_rule(delta, err, Fraction(r), tv, level, miss)
    )
    balance = _Balance(outward(delta - err, False), min(level, miss) / 2) if adaptive else None
    actual = (
        None
        if matched
        else _fit(
            outward(Fraction(outward(err, True)) + 2 * tv, True),
            outward(delta - err - 2 * tv, False),
            outward(min(Fraction(1), Fraction(r) + tv), True),
            level / 4 if balance else level,
            miss - balance.guard if balance else miss,
        )
    )
    rule = prior = bracket = None
    if matched:
        planned = design_matched(delta, err, Fraction(r), tv, level, miss)
        if planned is None:
            return None
        shots, rule, bracket = planned
        s = stake = None
    elif count and (actual is None or count[0] <= actual[0]):
        shots, rule, prior = count
        s = stake = None
    elif actual is not None:
        shots, stake, s = actual
    else:
        return None
    local = _nominal_local(delta, level, miss)
    batch = JointBatch(
        c.source,
        c.ledger,
        t,
        n,
        shots,
        lab.calibration_shots,
        lab.tv,
        level,
        terms,
        pairs,
        q.digest,
        stake,
        outward(err, True),
        rule,
        adaptive=balance,
    )
    return JointDesign(c, gain, miss, r, condition, batch, s, prior, local, lab.batch, bracket)
