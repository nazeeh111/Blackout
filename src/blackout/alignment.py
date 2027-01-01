"""Exact robust baseline for qubit-wise compatible independent parities.

Sign flips are sufficient for this measurement-only information model.
The certificate is relative to the box of simultaneous parity intervals.
Extra evidence (for example a rotated basis) can change the conclusion.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from ._io import write
from .circuits import Circuit, locals_of, parse
from .experiment import outward
from .training import Update, _terms


def _solve(rows):
    """Find a wire mask giving the requested sign change on every word."""
    pivots = {}
    for row, b in rows:
        while row:
            j = row.bit_length() - 1
            if j not in pivots:
                pivots[j] = row, b
                break
            other, c = pivots[j]
            row, b = row ^ other, b ^ c
        else:
            raise ValueError(
                "Alignment requires independent parities. A cycle can constrain the signs."
            )
    flips = 0
    for j, (row, b) in sorted(pivots.items()):
        if ((row & flips).bit_count() & 1) != b:
            flips |= 1 << j
    return flips


@dataclass(frozen=True)
class Alignment:
    """A classical decoder and its equivalent circuit of local Pauli gates."""

    update: Update
    empirical: bool
    mask: str
    worst_gain: float
    optimum: float
    comparison: object

    def decode(self, bits):
        """Apply to the specified product readout only, highest wire first."""
        if type(bits) is not str or len(bits) != len(self.mask) or set(bits) - set("01"):
            raise ValueError("Use a single register matching the mask")
        return format(int(bits, 2) ^ int(self.mask, 2), f"0{len(bits)}b")

    def select(self, lab, *, margin=0.0):
        """Test the actual proposal on the lab's current, possibly richer evidence."""
        return self.update.select(lab, anchors=tuple(self.update.observables), margin=margin)

    def dump(self):
        return dict(
            format="blackout.alignment/1",
            comparison=self.comparison.dump(),
            empirical=self.empirical,
            mask=self.mask,
            worst_gain=self.worst_gain,
            optimum=self.optimum,
            circuit=self.update.candidate,
        )

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)


def align(lab, observable, *, empirical=False):
    """Minimize an energy using reversible sign changes.

    By default optimize the worst-case change over the simultaneous
    parity box. With empirical=True, propose reversals by the observed
    signs instead. Check either proposal with .select(lab) before use.
    """
    if type(empirical) is not bool:
        raise ValueError("Specify empirical as a boolean")
    n = lab.initial.wires
    terms = _terms(observable, n)
    terms.pop("I", None)
    if not terms:
        raise ValueError("Use at least one nonconstant term")
    axes = {}
    supports = {}
    for w in terms:
        code = parse(w, n)
        for i, a in locals_of(code):
            if axes.setdefault(i, a) != a:
                raise ValueError("All terms must use the same Pauli axis on each shared wire")
        supports[w] = code[0] | code[1]
    _solve((v, 0) for v in supports.values())
    recorded = lab.compare(terms, anchors=())
    if recorded.status in ("unchecked", "conflict"):
        raise ValueError("Check for drift or incompatible evidence before alignment")
    bounds = {w: (-1.0, 1.0, 0) for w in terms}
    for row in recorded.proof["constraints"]:
        if row["kind"] == "parity" and row["word"] in terms:
            lo, hi, _ = bounds[row["word"]]
            bounds[row["word"]] = max(lo, row["lower"]), min(hi, row["upper"]), row["signed"]
    optimum = worst = Fraction()
    rows = []
    for w, c in terms.items():
        lo, hi, signed = bounds[w]
        gain = 2 * Fraction(c) * Fraction(lo if c > 0 else hi)
        invert = c * signed > 0 if empirical else gain > 0
        rows.append((supports[w], int(invert)))
        optimum += max(gain, 0)
        if invert:
            worst += gain
    flips = _solve(rows)
    circuit = Circuit(n)
    for i in sorted(axes):
        if (flips >> i) & 1:
            (circuit.z if axes[i] == "X" else circuit.x)(i)
    update = Update.between(lab.initial.source, Circuit(n), circuit, terms)
    return Alignment(
        update,
        empirical,
        format(flips, f"0{n}b"),
        outward(worst, False),
        outward(optimum, True),
        recorded,
    )
