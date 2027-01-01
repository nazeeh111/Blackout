"""Validate a frozen improvement. Try one observable bound, then price the full test."""

from __future__ import annotations

from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path

from ._algebra import PauliSpace
from ._confidence import payment
from ._io import fingerprint, read, real, strict, whole, write
from ._receipts import bind, home, reconcile
from .experiment import Question, outward
from .lab import Lab, _copy
from .power import _candidates, _setting
from .strata import Strata
from .trial import Trial


class Validation:
    """An interruptible decision about one fixed gain, independent of refitting.

    A positive decision always needs a lower bound above the margin.
    Evidence below margin + gain can end the search early. In the gap
    either decision is acceptable. A budget shortfall can cause abstention.
    """

    def __setattr__(self, name, value):
        if not name.startswith("_") and name in self.__dict__:
            raise AttributeError("A validation has one fixed comparison and error contract")
        super().__setattr__(name, value)

    def __init__(
        self,
        lab,
        result,
        *,
        gain,
        miss=0.1,
        early=4096,
        chunk=64,
        balanced=0,
        block=2048,
        allocation="information",
        seed=None,
    ):
        if lab.pending is not None or result.ledger != lab.ledger:
            raise ValueError("Finish the outstanding job and refresh the comparison")
        self._receipts = None
        self._exchange = False
        self._proposal = None
        self.lab = lab
        self.question = result.question
        self.start = len(lab._history)
        self.origin = lab.ledger
        self._configure(gain, miss, early, chunk, balanced, block, seed, allocation)
        self._actions = []

    def _configure(self, gain, miss, early, chunk, balanced, block, seed, allocation):
        if allocation not in ("information", "neyman"):
            raise ValueError("Use information or neyman for the allocation")
        self.allocation = allocation
        self.gain = real(gain, "target gain", 0, 1e100)
        if not self.gain:
            raise ValueError("Choose a positive target above the margin")
        self.miss = real(miss, "terminal miss probability", 1e-12, 0.5)
        self.early = whole(early, "early cap", 0, 10**9)
        self.chunk = whole(chunk, "job size", 1, 10**9)
        self.balanced = whole(balanced, "stratified cap", 0, 10**9)
        self.block = whole(block, "block size", 1, 10**9)
        if self.balanced and (
            not self.lab.anytime or self.block > self.balanced or self.block < len(self.question.terms)
        ):
            raise ValueError("Use anytime=True with at least one block and one shot per term")
        if seed is not None:
            if self.lab.initial.provenance != "simulation":
                raise ValueError("A chosen seed is only for simulation")
            whole(seed, "simulation seed")
        self.seed = seed
        q = self.question
        self._reverse = replace(
            q,
            terms=tuple((w, -x) for w, x in q.terms),
            offset=-q.offset if q.offset else 0.0,
            margin=outward(-Fraction(q.margin) - Fraction(self.gain), True),
        )

    def inspect(self):
        """Always return the original comparison, including after a negative screen."""
        return self.lab._view(self.question)[0]

    @property
    def proofs(self):
        """Each design can be reconciled against the final study with lab.verify."""
        return _copy(self._actions)

    def decision(self):
        """Return (status, certificate). A below-target decision need not imply harm."""
        c = self.inspect()
        if c.status == "better":
            return "better", c
        if c.status in ("conflict", "unchecked"):
            return c.status, c
        if c.upper < Fraction(self.question.margin) + Fraction(self.gain):
            return "below_target", c
        if self._actions and self._actions[0]["comparison"]["question"] == _copy(asdict(self._reverse)):
            other = self.lab._view(self._reverse)[0]
            if other.status == "better":
                return "below_target", other
        return "unresolved", c

    @property
    def status(self):
        return self.decision()[0]

    def _reserve_fallback(self, c):
        """Worst-case price of retaining ALL terms after the early batch."""
        lab = self.lab
        slots = {w: _setting(w, lab.initial.wires, lab.allowed) for w, _ in c.question.terms}
        level = payment(lab._fresh_alpha, len(lab._history) + 2)
        for terms, _, rule in _candidates(lab, c, self.gain, self.miss, level, slots, False, None):
            if rule.shots <= lab.batch:
                return rule.shots + min(rule.shots, len(terms)) * lab.calibration_shots
        return None

    def _opening(self, c, full):
        lab = self.lab
        if self._actions or not lab.anytime or not self.early:
            return
        space = lab._view(self.question)[1].space
        if not isinstance(space, PauliSpace) or space.pairs:
            return
        cap = min(self.early, lab.batch, lab.costs["remaining"] - lab.calibration_shots)
        if full.affordable:
            # Do not trade away a funded test for an exploratory shortcut.
            remaining = self._reserve_fallback(c)
            if remaining is None:
                return
            cap = min(cap, lab.costs["remaining"] - lab.calibration_shots - remaining)
        if cap < 1:
            return
        proposals = []
        for compared in (c, lab._view(self._reverse)[0]):
            item = lab.envelope(compared, shots=cap)
            if item is not None and item.estimated_growth > 0:
                proposals.append(item)
        if not proposals:
            return
        selected = max(proposals, key=lambda d: d.estimated_growth)
        if full.affordable:
            import math

            expected = math.log(1 / selected.batch.alpha) / selected.estimated_growth
            if expected + lab.calibration_shots >= min(full.cost_ceiling, cap + lab.calibration_shots):
                return
        return selected

    def _balanced(self, c, full):
        if not self.balanced or any(v["format"] == "blackout.allocation/1" for v in self._actions):
            return
        lab = self.lab
        remaining = lab.costs["remaining"]
        fee = len(c.question.terms) * lab.calibration_shots
        if full.affordable:
            reserve = self._reserve_fallback(c)
            if reserve is None or self.block + fee >= full.cost_ceiling:
                return
            remaining -= reserve
        blocks = min(
            self.balanced // self.block, lab.batch // self.block, remaining // (self.block + fee)
        )
        if blocks > 0:
            return lab.stratify(
                c,
                gain=self.gain,
                block=self.block,
                shots=blocks * self.block,
                allocation=self.allocation,
            )

    def _consistent(self):
        done = len(self.lab._history) - self.start
        if (
            done + int(self.lab.pending is not None) != len(self._actions)
            or self.lab._ledger_at(self.start) != self.origin
        ):
            raise ValueError("The lab changed outside this validation")
        for j, action in enumerate(self._actions):
            ticket = self.lab._history[self.start + j].batch if j < done else self.lab.pending
            if isinstance(ticket, Trial):
                if action["format"] != "blackout.power/1" or ticket.design != fingerprint(action):
                    raise ValueError("Another terminal test has been substituted")
            elif isinstance(ticket, Strata):
                if action["format"] != "blackout.allocation/1" or action["batch"] != ticket.dump():
                    raise ValueError("Another stratified request has been substituted")
            elif action["format"] != "blackout.envelope/1" or action["batch"] != ticket.dump():
                raise ValueError("Another sequential request has been substituted")

    def ask(self):
        """Reserve the next eligible stage, respecting all previous measurements."""
        self._consistent()
        if self.lab.pending is not None:
            return self.lab.pending
        if self._actions and self._actions[-1]["format"] == "blackout.power/1":
            return None
        if self.status != "unresolved":
            return None
        original = self.inspect()
        full = self.lab.power(original, gain=self.gain, miss=self.miss)
        first = self._opening(original, full) or self._balanced(original, full)
        if first is not None:
            ticket = self.lab.start(first)
            self._actions.append(first.dump())
            return ticket
        if not full.affordable:
            return None
        ticket = self.lab.start(full, seed=self.seed)
        self._actions.append(full.dump())
        return ticket

    def _bind_exchange(self, checkpoint):
        # Never republish a partly fulfilled callback ticket, even if a
        # provider would deduplicate some of the resubmissions.
        folder = home(checkpoint)
        if self._exchange and folder != self._receipts:
            raise ValueError("Keep the validation in its original exchange")
        pending = self.lab.pending
        if pending is not None:
            for source in (self._receipts, folder):
                if source and (
                    (source / pending.token).exists() or (source / (pending.token + ".json")).exists()
                ):
                    raise ValueError("Finish the outstanding callback request with its saved receipts")
        self._receipts = folder
        self._exchange = True

    def resume(self, reply, *, checkpoint=None):
        if self._exchange:
            raise ValueError("Continue through the exchange to preserve issued work")
        return self._accept(reply, checkpoint=checkpoint)

    def _accept(self, reply, *, checkpoint):
        self._consistent()
        if self.lab.pending is None:
            raise ValueError("No pending return")
        if checkpoint is not None and Path(checkpoint).exists() and read(checkpoint) != self.dump():
            raise FileExistsError("Load the existing validation first")
        self._receipts = bind(self._receipts, checkpoint, self.lab.pending)
        reconcile(self._receipts, self.lab.pending, reply)
        self.lab._record(self.lab.pending, reply)
        if checkpoint is not None:
            self.save(checkpoint, replace=True)
        return self.inspect()

    def run(self, acquire, *, checkpoint=None):
        """Supply a token-idempotent callback for each complete physical job."""
        if self._exchange:
            raise ValueError("Continue through the exchange to preserve issued work")
        if checkpoint is not None and Path(checkpoint).exists() and read(checkpoint) != self.dump():
            raise FileExistsError("Load the existing validation first")
        folder = self._receipts = bind(self._receipts, checkpoint, self.lab.pending)
        while (ticket := self.ask()) is not None:
            if checkpoint is not None:
                self.save(checkpoint, replace=True)
            if isinstance(ticket, (Trial, Strata)):
                response = ticket.collect(acquire, directory=folder)
            else:
                response = ticket.collect(acquire, directory=folder, chunk=self.chunk)
            self.resume(response, checkpoint=checkpoint)
        if checkpoint is not None:
            self.save(checkpoint, replace=True)
        return self.inspect()

    def dump(self):
        self._consistent()
        state = dict(
            format="blackout.validation/1",
            lab=self.lab.dump(),
            start=self.start,
            origin=self.origin,
            question=asdict(self.question),
            gain=self.gain,
            miss=self.miss,
            early=self.early,
            chunk=self.chunk,
            balanced=self.balanced,
            block=self.block,
            seed=self.seed,
            actions=self._actions,
            **(dict(exchange=True) if self._exchange else {}),
            **(dict(proposal=self._proposal) if self._proposal is not None else {}),
            **(dict(allocation=self.allocation) if self.allocation != "information" else {}),
        )
        return _copy({**state, "sha256": fingerprint(state)})

    def save(self, path, *, replace=False):
        if self._exchange and home(path) != self._receipts:
            raise ValueError("Keep the validation in its original exchange")
        if self.lab.pending is not None:
            bind(self._receipts, path, self.lab.pending)
        return write(path, self.dump(), replace=replace)

    @classmethod
    def load(cls, path, log):
        doc = read(path)
        strict(
            doc,
            (
                "format lab start origin question gain miss early chunk balanced block seed actions sha256"
                + (" allocation" if "allocation" in doc else "")
                + (" exchange" if "exchange" in doc else "")
                + (" proposal" if "proposal" in doc else "")
            ).split(),
        )
        if doc["format"] != "blackout.validation/1" or doc["sha256"] != fingerprint(
            {k: v for k, v in doc.items() if k != "sha256"}
        ):
            raise ValueError("Damaged validation")
        self = cls.__new__(cls)
        self.lab = Lab.from_dict(doc["lab"], log)
        self._receipts = home(path)
        self._exchange = doc.get("exchange", False)
        if type(self._exchange) is not bool:
            raise ValueError("Invalid exchange marker")
        self._proposal = doc.get("proposal")
        self.start = whole(doc["start"], "initial history", 0, len(self.lab._history))
        self.origin = doc["origin"]
        self.question = Question.from_dict(doc["question"], log.wires)
        self._configure(
            allocation=doc.get("allocation", "information"),
            **{k: doc[k] for k in ("gain", "miss", "early", "chunk", "balanced", "block", "seed")},
        )
        self._actions = doc["actions"]
        if type(self._actions) is not list or len(self._actions) > 3:
            raise ValueError("Unexpected experiment count")
        self._consistent()
        for i, action in enumerate(self._actions):
            self.lab.verify(action)
            query = Question.from_dict(action["comparison"]["question"], log.wires)
            if action["format"] == "blackout.envelope/1":
                if (
                    i
                    or query not in (self.question, self._reverse)
                    or action["batch"]["shots"] > self.early
                ):
                    raise ValueError("Changed screening question")
            elif action["format"] == "blackout.allocation/1":
                if (
                    query != self.question
                    or action["gain"] != self.gain
                    or sum(action["batch"]["allocation"]) != self.block
                    or action["batch"]["blocks"] * self.block > self.balanced
                    or any(p["format"] == action["format"] for p in self._actions[:i])
                ):
                    raise ValueError("Changed stratified stage")
            elif (
                query != self.question
                or action["gain"] != self.gain
                or action["miss"] != self.miss
                or action["status"] not in ("minimum", "sufficient")
                or i != len(self._actions) - 1
            ):
                raise ValueError("Changed terminal test")
        if self.dump() != doc:
            raise ValueError("Replay differs")
        return self
