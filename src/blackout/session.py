"""An explicit ask/return protocol for offline and asynchronous training.

There is no backend discovery, authentication or implicit submission. A pending
request is deterministic and bound to a source, checkpoint and task. A lab can
submit it independently, retain its job ID, then resume with observed counts.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

import numpy as np

from ._io import fingerprint, label, read, real, strict, whole, write
from .evidence import Archive, Block, Bound, Contrast
from .geometry import Designer, Setting, nuclear
from .policy import Policy, Task


@dataclass(frozen=True)
class Request:
    token: str
    source: str
    settings: tuple[Setting, ...]
    sensitivity: float
    bias_bound: float
    calibration_shots: int
    reason: str

    @property
    def shots(self):
        return sum(s.shots for s in self.settings)

    def dump(self):
        return json.loads(json.dumps(asdict(self)))

    def circuits(self):
        from .circuits import analyser

        return [analyser(s).qasm() for s in self.settings]

    def reply(self, counts, *, job, lost=None):
        """Build one reply. Counts for every circuit use q1 q0 order."""
        label(job, "hardware job reference")
        if not isinstance(counts, (tuple, list)) or len(counts) != len(self.settings):
            raise ValueError("Return exactly one histogram per setting")
        if lost is None:
            lost = [0] * len(counts)
        if not isinstance(lost, (tuple, list)) or len(lost) != len(counts):
            raise ValueError("Lost count shape")
        blocks = []
        for i, (setting, histogram, dropped) in enumerate(
            zip(self.settings, counts, lost, strict=True)
        ):
            block = Block(
                self.source,
                f"{job}/{i}",
                setting,
                histogram,
                dropped,
                self.sensitivity,
                self.bias_bound,
                self.calibration_shots if i == 0 else 0,
            )
            blocks.append(asdict(block))
        return json.loads(
            json.dumps(
                dict(
                    format="blackout.return/2",
                    request=self.token,
                    source=self.source,
                    job=job,
                    blocks=blocks,
                )
            )
        )


@dataclass(frozen=True)
class Decision:
    status: str
    classical: float
    reference: Policy
    candidate: Policy | None
    bound: Bound | None
    request: Request | None
    costs: dict
    certificate: dict | None

    @property
    def selected(self):
        return self.candidate if self.status == "accept" else self.reference

    def dump(self):
        return dict(
            status=self.status,
            classical=self.classical,
            reference=self.reference.dump(),
            candidate=self.candidate.dump() if self.candidate is not None else None,
            bound=self.bound.dump() if self.bound else None,
            request=self.request.dump() if self.request else None,
            costs=self.costs,
            certificate=self.certificate,
        )


def _menu_assign(archive, c, budget, sensitivity):
    """Exact allocation on an orthogonal logged menu by diminishing returns."""
    import heapq

    g = np.diag(archive.information)
    idx = [j for j in range(4) if c[j] != 0]
    increments = [0] * 4
    s2 = sensitivity**2

    def priority(i):
        old = g[i] + increments[i] * s2
        return -math.inf if old == 0 else -(c[i] ** 2 * s2) / (old * (old + s2))

    heap = [(priority(i), i) for i in idx]
    if not heap:
        return ()
    heapq.heapify(heap)
    for _ in range(budget):
        _, i = heapq.heappop(heap)
        increments[i] += 1
        heapq.heappush(heap, (priority(i), i))
    return tuple(
        Setting(n, archive.menu[0][i // 2], archive.menu[1][i % 2])
        for i, n in enumerate(increments)
        if n
    )


def _bootstrap(archive, budget):
    angles = archive.menu or ((0.0, math.pi / 2), (0.0, math.pi / 2))
    m = [Setting(1, a, b) for a in angles[0] for b in angles[1]]
    g = archive.information
    selected = []
    rank = archive.rank
    for s in m:
        x = archive.rows(s)
        after = g + x.T @ x
        r = int(np.linalg.matrix_rank(after, tol=max(1.0e-12, np.linalg.norm(after, ord=2) * 1.0e-12)))
        if r > rank:
            selected.append(s)
            g = after
            rank = r
    if budget < len(selected) or rank < 4:
        return ()
    k = len(selected)
    return tuple(
        Setting(budget // k + int(i < budget % k), s.left, s.right) for i, s in enumerate(selected)
    )


class Trainer:
    """Offline policy fitting, paired decision tests and experiment design.

    budget counts *additional* attempts including calibration. Existing
    measurements remain in total cost. The default zero budget is read-only.
    Repeated calls to ask() produce the same next request until resume().
    """

    def __init__(
        self,
        archive: Archive,
        task: Task,
        *,
        candidate=None,
        incumbent=None,
        budget=0,
        batch=512,
        sensitivity=1.0,
        bias_bound=0.0,
        margin=0.0,
        calibration_shots=0,
        mode="product",
        seed=42,
        approximation=0.0,
    ):
        if not isinstance(archive, Archive) or not isinstance(task, Task):
            raise TypeError("Provide an Archive and a Task")
        if mode not in ("product", "bell") or (mode == "bell" and archive.menu):
            raise ValueError("Bell mode needs joint access and a planar source")
        self.initial = archive
        self.archive = archive
        self.task = task
        self.budget = whole(budget, "additional budget", 0, 10**9)
        self.batch = whole(batch, "batch", 2, 10**6)
        self.sensitivity = real(sensitivity, "sensitivity", 1e-6, 1)
        self.bias_bound = real(bias_bound, "bias bound", 0, 2)
        self.calibration_shots = whole(calibration_shots, "calibration shots", 0, 10**9)
        self.margin = real(margin, "margin", 0, 1)
        self.approximation = real(approximation, "approximation", 0, 2)
        self.mode = mode
        self.seed = whole(seed, "seed")
        self.candidate = candidate
        self.incumbent = incumbent
        self._history = []
        self._current = None
        for plan in [candidate, incumbent]:
            if plan is not None:
                if not isinstance(plan, Policy):
                    raise TypeError("Expected a Policy")
                task.compile(plan, archive)

    def _config(self):
        return dict(
            weights=[list(r) for r in self.task.weights],
            candidate=self.candidate.dump() if self.candidate else None,
            incumbent=self.incumbent.dump() if self.incumbent else None,
            budget=self.budget,
            batch=self.batch,
            sensitivity=self.sensitivity,
            bias_bound=self.bias_bound,
            mode=self.mode,
            calibration_shots=self.calibration_shots,
            margin=self.margin,
            seed=self.seed,
            approximation=self.approximation,
        )

    @property
    def costs(self):
        current = self.archive.costs
        start = self.initial.costs["total"]
        fresh = current["total"] - start
        return {
            **current,
            "archive": start,
            "additional": fresh,
            "remaining": self.budget - fresh,
            "acquisitions": len(self._history),
            "inconclusive_before_acquisition": len(self._history),
        }

    def _plan(self, change, interval, n):
        if change is None:
            return _bootstrap(self.archive, n), "cover unknown source directions", None
        c = np.array(change.coef)
        if self.archive.menu:
            return (
                _menu_assign(self.archive, c, n, self.sensitivity),
                "resolve a logged setting contrast",
                None,
            )
        # Each previous product block contributes v^2 xx^T. A past Bell
        # block uses a conservative proxy. See docs/design.md for scope.
        solver = Designer(self.archive.information, c, sensitivity=self.sensitivity, mode=self.mode)
        # Prevent a tiny partial batch for a large gap. The forecast is only
        # a sizing heuristic. Only assess(), after the actual return, can pass.
        target = None
        choice = None
        if interval.supported:
            available = (
                abs(interval.estimate - self.margin)
                - interval.systematic
                - interval.missing
                - interval.approximation
                - interval.projection
            )
            if available > 0:
                target = (available / 6.0) ** 2
                choice = solver.minimum(target, limit=n)
                if choice is not None and not choice.shots:
                    choice = None
        if choice is None:
            choice = solver.solve(n)
            target = None
        return (
            choice.settings,
            "minimize direct contrast variance",
            solver.certificate(choice, target=target),
        )

    def _decide(self):
        archive, task = self.archive, self.task
        rate, classic = task.classical()
        old = self.incumbent or classic
        candidate = self.candidate
        costs = self.costs

        def result(state, bound=None, request=None, design=None):
            return Decision(state, float(rate), old, candidate, bound, request, costs, design)

        from .robust import conflicts, supported_chsh

        issue = conflicts(archive)
        if issue:
            return result("conflict", design=issue)
        if self.incumbent is None and self.candidate is None and task.suffices(archive):
            return result("classical")
        if candidate is None and archive.rank and task.chsh and not archive.menu:
            candidate = supported_chsh(archive, task).policy
        if candidate is None and archive.rank == 4:
            candidate = task.fit(archive, seed=self.seed)
        bound = change = None
        if candidate is not None:
            c = task.compile(candidate, archive) - task.compile(old, archive)
            change = Contrast(c.offset, c.coef, self.approximation)
            bound = archive.assess(change, margin=self.margin)
            if bound.verdict == "better":
                return result("accept", bound)
            if bound.verdict == "worse" and self.candidate is not None:
                return result("reject", bound)
            if not any(change.coef):
                if self.candidate is not None:
                    return result(
                        "tie"
                        if not c.offset and not self.approximation and not self.margin
                        else "hold",
                        bound,
                    )
                return result("fallback", bound)
            if bound.supported and bound.approximation >= nuclear(np.asarray(change.coef)) * 2 + abs(
                change.offset - self.margin
            ):
                return result("hold", bound)
        capacity = min(self.batch, costs["remaining"] - self.calibration_shots)
        if capacity < 2:
            return result("unsupported" if bound is None or not bound.supported else "hold", bound)
        if self.candidate is None and archive.rank < 4:
            change = None
        settings, reason, doc = self._plan(change, bound, capacity)
        if not settings:
            return result("unsupported", bound)
        body = {
            "format": "blackout.ask/2",
            "ledger": archive.digest,
            "config": self._config(),
            "round": len(self._history),
            "settings": [asdict(x) for x in settings],
        }
        request = Request(
            fingerprint(body),
            archive.source,
            settings,
            self.sensitivity,
            self.bias_bound,
            self.calibration_shots,
            reason,
        )
        return result("measure", bound, request, doc)

    def inspect(self):
        if self._current is None:
            self._current = self._decide()
        return self._current

    def ask(self):
        return self.inspect().request

    def resume(self, reply):
        """Append exactly one complete, matching batch or leave the state unchanged."""
        submitted = strict(reply, {"format", "request", "source", "job", "blocks"})
        req = self.ask()
        if (
            req is None
            or submitted["format"] != "blackout.return/2"
            or submitted["source"] != req.source
            or submitted["request"] != req.token
        ):
            raise ValueError("Stale, unscheduled or mismatched batch")
        if type(submitted["blocks"]) is not list:
            raise ValueError("Expected a list of blocks")
        blocks = tuple(Block.from_dict(b) for b in submitted["blocks"])
        expected = req.reply(
            [b.counts for b in blocks], job=submitted["job"], lost=[b.lost for b in blocks]
        )
        if fingerprint(expected) != fingerprint(submitted):
            raise ValueError("Changed measurement, provenance, ordering or charge")
        updated = self.archive.add(*blocks)
        if updated.provenance == "archive":
            # The original archived prefix remains labelled in the checkpoint.
            # Appended external data never inherit an archive's provenance.
            from dataclasses import replace

            updated = replace(updated, provenance="external-unverified")
        if updated.costs["total"] - self.initial.costs["total"] > self.budget:
            raise ValueError("Budget exceeded")
        self.archive = updated
        self._history.append(expected)
        self._current = None

        return self.inspect()

    def run(self, acquire, *, checkpoint=None):
        """Execute a supplied callback only. Save the pending token before each call."""
        if checkpoint is not None:
            from pathlib import Path

            if Path(checkpoint).exists() and read(checkpoint) != self.dump():
                raise FileExistsError("Existing checkpoint belongs to another run or stage")
        while (request := self.ask()) is not None:
            if checkpoint is not None:
                self.save(checkpoint, replace=True)
            self.resume(acquire(request))
        if checkpoint is not None:
            self.save(checkpoint, replace=True)
        return self.inspect()

    def dump(self):
        body = {
            "format": "blackout.study/2",
            "archive": self.initial.dump(),
            "config": self._config(),
            "history": self._history,
            "decision": self.inspect().dump(),
        }
        return json.loads(json.dumps({**body, "sha256": fingerprint(body)}, allow_nan=False))

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)

    @classmethod
    def from_dict(cls, doc):
        strict(doc, {"format", "archive", "config", "history", "decision", "sha256"})
        if (
            doc["format"] != "blackout.study/2"
            or fingerprint({k: v for k, v in doc.items() if k != "sha256"}) != doc["sha256"]
        ):
            raise ValueError("Changed or unsupported checkpoint")
        if type(doc["config"]) is not dict or type(doc["history"]) is not list:
            raise ValueError("Bad checkpoint")
        config = dict(doc["config"])
        task = Task(config.pop("weights"))
        for key in ("candidate", "incumbent"):
            if config[key] is not None:
                config[key] = Policy.from_dict(config[key])
        study = cls(Archive.from_dict(doc["archive"]), task, **config)
        for receipt in doc["history"]:
            study.resume(receipt)
        if study.dump()["sha256"] != doc["sha256"]:
            raise ValueError("Checkpoint replay differs. Check numerical environment and data.")
        return study

    @classmethod
    def load(cls, path):
        return cls.from_dict(read(path))

    def export(self, path):
        from .circuits import export_policy

        return export_policy(self.inspect().selected, path, self.inspect().status, self.archive.digest)
