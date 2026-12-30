"""Train, checkpoint a proposed experiment and refit on each actual return."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ._io import fingerprint, read, real, strict, whole, write
from .circuits import Circuit
from .lab import Lab
from .policy import CHSH, Task
from .training import Update


def _copy(data):
    return json.loads(json.dumps(data, allow_nan=False))


class Run:
    """Bind a circuit or policy recipe to a laboratory ledger.

    For a fixed pairwise comparison use Lab.run. This class *re-optimizes*
    on every new ledger. The reference circuit or classical optimum stays
    fixed. Only a separately checked improvement is selected for export.
    """

    @classmethod
    def circuit(cls, lab, circuit, loss, initial, *, steps=80, anchors=None, margin=0.0, width=None):
        if not isinstance(circuit, Circuit):
            raise TypeError("Use a Circuit")
        return cls(
            lab,
            dict(
                kind="fit",
                circuit=circuit.serialize(),
                loss=loss,
                initial=circuit.parameters(initial).tolist(),
                steps=steps,
                anchors=anchors,
                margin=margin,
                width=width,
            ),
        )

    @classmethod
    def policy(cls, lab, task=CHSH, *, pair=(0, 1), anchors=(), margin=0.0, width=None):
        return cls(
            lab,
            dict(
                kind="policy", task=task.weights, pair=pair, anchors=anchors, margin=margin, width=width
            ),
        )

    def __init__(self, lab, recipe):
        if not isinstance(lab, Lab):
            raise TypeError("Pass a Lab")
        self.lab = lab
        self._recipe = _copy(recipe)
        cfg = self._recipe
        kind = cfg.get("kind")
        if kind == "fit":
            strict(cfg, "kind circuit loss initial steps anchors margin width".split())
            net = Circuit.from_dict(cfg["circuit"])
            net.parameters(cfg["initial"])
            if net.wires != lab.initial.wires or not net.names:
                raise ValueError("Supply trainable gates and the same register width")
            whole(cfg["steps"], "steps", 1, 10000)
        elif kind == "policy":
            strict(cfg, "kind task pair anchors margin width".split())
            Task(cfg["task"])
        else:
            raise ValueError("Unsupported recipe")
        if cfg["width"] is not None:
            real(cfg["width"], "width", 0.0)
        real(cfg["margin"], "margin", 0.0)
        if lab.pending is not None:
            raise ValueError("Resume the existing pending run first")
        self._current = None
        self._metadata = {}
        self._pricing = None
        self._invoice = []
        self._previous = None

    @property
    def kind(self):
        return self._recipe["kind"]

    @property
    def pricing(self):
        return self._pricing

    @property
    def information(self):
        self.inspect()
        return _copy(self._metadata)

    @property
    def prior_comparison(self):
        """The frozen rival's outcome, before refitting, if available."""
        return self._previous

    def _proposal(self):
        cfg = self._recipe
        net = Circuit.from_dict(cfg["circuit"])
        fitted = self.lab.fit(
            net, cfg["loss"], cfg["initial"], steps=cfg["steps"], anchors=cfg["anchors"]
        )
        decision = fitted.select(self.lab, margin=cfg["margin"])
        angles = fitted.angles
        method = fitted.method
        probes = 0
        q = decision.comparison
        # At a flat, uninformative prior, a nominal optimum can coincide
        # with the incumbent. Probe alternatives on CPU. Even a promising
        # counterfactual must pass the usual evidence check before deployment.
        if q.status == "unresolved" and q.upper - q.lower <= 1.0e-7 and self.lab.costs["remaining"]:
            theta = np.array(cfg["initial"], dtype=float)
            incumbent = net.bound(theta)
            for i in range(min(8, len(theta))):
                t = theta.copy()
                t[i] = math.remainder(t[i] + math.pi, 2 * math.pi)
                trial = Update.between(self.lab.initial.source, incumbent, net.bound(t), cfg["loss"])
                other = trial.select(self.lab, anchors=fitted.anchors, margin=cfg["margin"])
                probes += 1
                if other.comparison.status not in ("better", "unresolved"):
                    continue
                if other.comparison.upper > max(cfg["margin"], decision.comparison.upper) + 1.0e-7:
                    decision = other
                    angles = tuple(t)
                    method = "exploratory rotation"
                if decision.accepted:
                    break
        self._metadata = dict(
            method=method,
            angles=angles,
            evaluations=fitted.evaluations,
            rejected_steps=fitted.failed_steps,
            exploratory_tests=probes,
            selected="candidate" if decision.accepted else "reference",
        )
        return decision

    def inspect(self):
        if self._current is None or self._current.comparison.ledger != self.lab.ledger:
            cfg = self._recipe
            if self.kind == "policy":
                decision = self.lab.policies(
                    Task(cfg["task"]),
                    pair=cfg["pair"],
                    anchors=cfg["anchors"] or (),
                    margin=cfg["margin"],
                )
                self._metadata = dict(policy=decision.status, classical=str(decision.classical))
            else:
                decision = self._proposal()
            self._current = decision
            if not self._invoice or self._invoice[-1]["ledger"] != self.lab.ledger:
                self._invoice.append(
                    dict(
                        ledger=self.lab.ledger,
                        information=_copy(self._metadata),
                        status=decision.comparison.status,
                    )
                )
        return self._current

    def ask(self):
        if self.lab.pending is not None:
            return self.lab.pending
        current = self.inspect()
        c = current.comparison
        if c.status != "unresolved" or getattr(current, "status", None) == "classical":
            return None
        width = self._recipe["width"]
        if width is None:
            return self.lab.ask(c)
        self._pricing = self.lab.minimum(c, width)
        return self.lab.reserve(self._pricing) if self._pricing.forecast else None

    def resume(self, reply, *, checkpoint=None):
        """Re-evaluate the exact proposal first. Then optimize on the new counts."""
        if checkpoint is not None and Path(checkpoint).exists() and read(checkpoint) != self.dump():
            raise FileExistsError("Load the checkpoint before returning measurements")
        self._previous = self.lab.resume(reply)
        self._current = None
        self._pricing = None
        if checkpoint is not None:
            self.save(checkpoint, replace=True)
        result = self.inspect()
        if checkpoint is not None:
            self.save(checkpoint, replace=True)
        return result

    def run(self, acquire, *, checkpoint=None):
        """Call a user backend with a durable request token and bounded cost."""
        if checkpoint is not None and Path(checkpoint).exists() and read(checkpoint) != self.dump():
            raise FileExistsError("Load the existing run before continuing")
        while (ticket := self.ask()) is not None:
            if checkpoint is not None:
                self.save(checkpoint, replace=True)
            self.resume(acquire(ticket), checkpoint=checkpoint)
        if checkpoint is not None:
            self.save(checkpoint, replace=True)
        return self.inspect()

    def dump(self):
        data = dict(
            format="blackout.training/2", lab=self.lab.dump(), recipe=self._recipe, fits=self._invoice
        )
        return _copy({**data, "sha256": fingerprint(data)})

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)

    @classmethod
    def load(cls, path, log):
        data = read(path)
        strict(data, "format lab recipe fits sha256".split())
        if data.pop("sha256") != fingerprint(data) or data["format"] != "blackout.training/2":
            raise ValueError("Damaged training run")
        lab = Lab.from_dict(data["lab"], log)
        # Validate the recipe on a clean view. Restore the exact recorded
        # request without solving again or relying on platform-specific SVDs.
        run = cls(Lab(log), data["recipe"])
        run.lab = lab
        run._invoice = data["fits"]
        if type(run._invoice) is not list or len(run._invoice) > lab.costs["acquisitions"] + 1:
            raise ValueError("Unexpected training history")
        for row in run._invoice:
            strict(row, "ledger information status".split())
        return run

    def export(self, path):
        from .audit import check

        current = self.inspect()
        check(current.comparison.dump())
        return current.export(path)
