"""Circuit identification from measured, local output moments.

A one-layer model has one RX per site followed by commuting ZZ interactions.
The compiler does not use a target Hamiltonian or require statevector access.
See docs/dynamics.md for the phase identity and identifiability conditions.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._io import real, whole, write
from .circuits import Circuit, parse, word_name
from .optimize import Fit, Optimizer
from .shadows import Shadows, Unsupported


def chain(wires):
    whole(wires, "wires", 1, 65536)
    return tuple((j, j + 1) for j in range(wires - 1))


def _edges(n, edges):
    edges = chain(n) if edges is None else tuple(edges)
    pairs = []
    for i, j in edges:
        whole(i, "wire", 0, n - 1)
        whole(j, "wire", 0, n - 1)
        if i == j:
            raise ValueError("No self loops")
        pairs.append((min(i, j), max(i, j)))
    if len(pairs) != len(set(pairs)):
        raise ValueError("Repeated coupling")
    return tuple(pairs)


def ising(wires, edges=None):
    out = Circuit(wires)
    for i in range(wires):
        out.rx(i, f"x{i}")
    for i, j in _edges(wires, edges):
        out.zz(i, j, f"zz{i}_{j}")
    return out


def local_words(wires):
    return tuple(f"{a}{i}" for i in range(wires) for a in "XYZ")


def product_inputs(wires, count=2, *, seed=47):
    whole(wires, "wires", 1, 65536)
    whole(count, "count", 1, 100000)
    x = np.random.default_rng(seed).normal(size=(count, wires, 3))
    return x / np.linalg.norm(x, axis=2, keepdims=True)


def _check_inputs(x):
    x = np.asarray(x, dtype=float)
    if (
        x.ndim != 3
        or x.shape[2] != 3
        or not min(x.shape)
        or not np.all(np.isfinite(x))
        or np.max(np.linalg.norm(x, axis=2)) > 1 + 1e-8
    ):
        raise ValueError("Expected (inputs, wires, XYZ) product Bloch vectors")
    return x


def local_prediction(inputs, params, edges=None):
    """Closed form for observables X, Y and Z on any simple interaction graph."""
    x = _check_inputs(inputs)
    n = x.shape[1]
    edges = _edges(n, edges)
    p = np.asarray(params, dtype=float)
    if p.shape != (n + len(edges),) or not np.all(np.isfinite(p)):
        raise ValueError("Wrong angle count")
    c, s = np.cos(p[:n]), np.sin(p[:n])
    z = s * x[:, :, 1] + c * x[:, :, 2]
    t = x[:, :, 0] + 1j * (c * x[:, :, 1] - s * x[:, :, 2])
    for theta, (i, j) in zip(p[n:], edges, strict=True):
        a, b = math.cos(theta), 1j * math.sin(theta)
        t[:, i] *= a + b * z[:, j]
        t[:, j] *= a + b * z[:, i]
    return np.stack([t.real, t.imag, z], axis=2)


def paired_bases(wires, edges=None, *, colors=None):
    """X/Y against Z cuts. Every supplied pair appears at least once.

    Returns one global Z reference and two settings per binary cut.
    Supply a proper coloring to compress the number of cuts.
    """
    edges = _edges(wires, edges)
    if colors is None:
        adjacent = [set() for _ in range(wires)]
        for i, j in edges:
            adjacent[i].add(j)
            adjacent[j].add(i)
        colors = {}
        for i in sorted(range(wires), key=lambda j: (-len(adjacent[j]), j)):
            used = {colors[k] for k in adjacent[i] if k in colors}
            colors[i] = next(k for k in range(len(used) + 1) if k not in used)
        colors = [colors[j] for j in range(wires)]
    if (
        len(colors) != wires
        or any(type(i) is not int or not 0 <= i < wires for i in colors)
        or any(colors[i] == colors[j] for i, j in edges)
    ):
        raise ValueError("The supplied coloring leaves an unmeasured edge")
    patterns = [[2] * wires]
    for b in range(max(colors).bit_length()):
        for axis in (0, 1):
            patterns.append([axis if (v >> b) & 1 else 2 for v in colors])
    return np.array(patterns, dtype=np.int8)


def _word(k, i, j):
    return f"{k}{i} Z{j}" if i < j else f"Z{j} {k}{i}"


def _phase(log, i, j, factor):
    # The two complex conditional numerators c +/- w are proportional
    # to exp(+/- i beta) with the same nuisance factor.
    words = (f"X{i}", f"Y{i}", _word("X", i, j), _word("Y", i, j))
    data = [log.coverage(w) for w in words]
    if min(d.matches - d.lost for d in data) == 0:
        return None
    x, y, u, v = [d.mean for d in data]
    c = x + 1j * y
    w = u + 1j * v
    h = (c + w) * (c - w).conjugate()
    errors = [math.sqrt(factor / d.matches) + d.lost / d.matches + log.bias_bound for d in data]
    radius = math.hypot(errors[0] + errors[2], errors[1] + errors[3])
    arc = math.pi / 2
    if min(abs(c + w), abs(c - w)) > radius:
        arc = 0.5 * (math.asin(radius / abs(c + w)) + math.asin(radius / abs(c - w)))
    return h, arc, min(d.matches for d in data)


@dataclass(frozen=True)
class Edge:
    wires: tuple[int, int]
    phase: float
    corroborating_views: int
    interval_center: float | None
    half_width: float
    excludes_zero: bool
    incompatible: bool


def _phase_dist(a, b):
    return abs((a - b + math.pi / 2) % math.pi - math.pi / 2)


def scan(logs, edges=None, *, alpha=0.05):
    """Estimate principal ZZ angles modulo pi. Empty support stays unknown.

    Intervals are simultaneous over both orientations, all input probes and
    all pairs on the register. They are conditional on a one-step Ising
    model with product input. The test accepts a change of graph but does
    not silently replace missing XZ or YZ observations by zeros.
    """
    if not logs:
        raise ValueError("Need at least one log")
    n = logs[0].wires
    if any(getattr(q, "schedule", "fixed") != "fixed" for q in logs):
        raise ValueError("The simultaneous phase scan requires an exogenous fixed schedule")
    if any(q.wires != n for q in logs):
        raise ValueError("Log widths differ")
    alpha = real(alpha, "alpha", 1.0e-12, 0.5)
    factor = 2 * math.log(2 * len(logs) * max(1, 2 * n * n) / alpha)
    results = []
    for i, j in _edges(n, edges):
        views = []
        for log in logs:
            for left, right in ((i, j), (j, i)):
                obs = _phase(log, left, right, factor)
                if obs is not None:
                    views.append(obs)
        if not views:
            raise Unsupported([f"X{i}/Y{i} against Z{j} (or reverse)"])
        moment = sum(h * m for h, _, m in views)
        theta = 0.5 * float(np.angle(moment))
        angles = [0.5 * float(np.angle(h)) for h, _, _ in views]
        k = min(range(len(views)), key=lambda u: views[u][1])
        w = views[k][1]
        center = angles[k]
        disagreement = any(
            _phase_dist(center, a) > w + b[1] + 1.0e-12 for a, b in zip(angles, views, strict=True)
        )
        results.append(
            Edge(
                (i, j),
                theta,
                len(views),
                center if w < math.pi / 2 else None,
                w,
                abs(center) > w and not disagreement,
                disagreement,
            )
        )
    return results


def initialize(inputs, logs, edges=None):
    x = _check_inputs(inputs)
    n = x.shape[1]
    edges = _edges(n, edges)
    if len(logs) != len(x) or any(a.wires != n for a in logs):
        raise ValueError("Input and log count mismatch")
    phases = scan(logs, edges)
    z = np.array([log.moments([f"Z{i}" for i in range(n)]) for log in logs])
    rotations = []
    # If X and Y are available, undo the inferred neighboring phase
    # in a weighted cross product. Never divide by a vanishing coherence.
    # Z alone can give a nearly singular two-probe regression.
    transfer = np.ones_like(z, dtype=complex)
    for edge in phases:
        i, j = edge.wires
        c, s = math.cos(edge.phase), 1j * math.sin(edge.phase)
        transfer[:, i] *= c + s * z[:, j]
        transfer[:, j] *= c + s * z[:, i]
    for i in range(n):
        design = x[:, i, 1:]
        if np.linalg.matrix_rank(design, tol=1.0e-7) < 2:
            raise ValueError(f"Probe inputs do not identify RX on wire {i}")
        cross = 0.0j
        norm = 0.0
        for k, log in enumerate(logs):
            xt, yt = log.coverage(f"X{i}"), log.coverage(f"Y{i}")
            if min(xt.matches - xt.lost, yt.matches - yt.lost) <= 0:
                continue
            d = transfer[k, i]
            yscaled = ((xt.mean + 1j * yt.mean) * d.conjugate()).imag
            cross += (x[k, i, 2] + 1j * x[k, i, 1]) * (z[k, i] * abs(d) ** 2 - 1j * yscaled)
            norm += (x[k, i, 1] ** 2 + x[k, i, 2] ** 2) * abs(d) ** 2
        if norm > 1.0e-6 and abs(cross) > 1.0e-6:
            rotations.append(float(np.angle(cross)))
        else:
            s, c = np.linalg.lstsq(design, z[:, i], rcond=1.0e-10)[0]
            rotations.append(math.atan2(s, c))
    return np.array(rotations + [e.phase for e in phases])


def diagnostic_words(wires, edges):
    return local_words(wires) + tuple(
        _word(k, i, j) for edge in edges for i, j in (edge, edge[::-1]) for k in "XY"
    )


@dataclass(frozen=True)
class Dynamics:
    circuit: Circuit
    fit: Fit
    initial: np.ndarray
    terms: tuple[str, ...]
    probes: tuple[str, ...]
    accounting: dict

    def export(self, path):
        root = Path(path)
        root.mkdir(parents=True, exist_ok=False)
        (root / "model.qasm").write_text(
            self.circuit.qasm(self.fit.angles, measure=False), encoding="utf8"
        )
        write(
            root / "model.json",
            dict(
                format="blackout.dynamics/2",
                circuit=self.circuit.serialize(),
                training=self.fit.report(),
                initial=self.initial.tolist(),
                observables=list(self.terms),
                probes=list(self.probes),
                costs=self.accounting,
            ),
        )
        return root


def learn(
    inputs,
    logs,
    *,
    edges=None,
    steps=60,
    initial=None,
    observables=None,
    max_paths=250000,
    engine="auto",
    likelihood_options=None,
):
    """Learn executable RX/ZZ dynamics from measured outputs only.

    Set initial explicitly for log schemas supporting only a subset of the
    phase diagnostics. No target circuit or field information is consulted.
    Specify observables='supported' to train only on common measured diagnostics.
    """
    x = _check_inputs(inputs)
    n = x.shape[1]
    edges = _edges(n, edges)
    if len(logs) != len(x) or any(log.wires != n for log in logs):
        raise ValueError("One log per input")
    if any(logs[i].overlaps(logs[j]) for i in range(len(logs)) for j in range(i)):
        raise ValueError("Do not reuse one physical run for two probes")
    c = ising(n, edges)
    automatic = initial is None
    if initial is None:
        initial = initialize(x, logs, edges)
    from .ising import IsingKernel, measured_words

    if engine == "refine":
        from .likelihood import TreeLikelihood

        warm = learn(
            x,
            logs,
            edges=edges,
            steps=steps,
            initial=None if automatic else initial,
            observables=observables,
            engine="weighted",
        )
        full = TreeLikelihood(x, logs, edges=edges, **(likelihood_options or {}))
        result = full.refine(warm.fit.angles)
        accounting = {
            **warm.accounting,
            "objective": "refine",
            "base_fit": warm.fit.report(),
            "likelihood": full.stats(),
            "evaluations": warm.accounting["evaluations"] + result.evaluations,
            "failed_steps": warm.accounting["failed_steps"] + result.rejected,
        }
        return Dynamics(warm.circuit, result, warm.initial, warm.terms, warm.probes, accounting)
    if engine not in ("auto", "paths", "factor", "weighted", "likelihood"):
        raise ValueError("Choose auto, paths, factor, weighted, refine or likelihood")
    if likelihood_options is not None and engine != "likelihood":
        raise ValueError("Readout options require engine='likelihood'")
    if engine == "likelihood":
        if observables is not None:
            raise ValueError("Likelihood uses every outcome. Do not select diagnostic terms.")
        observables = ()
    if observables is None:
        observables = diagnostic_words(n, edges)
    elif isinstance(observables, str) and observables == "supported":
        observables = measured_words(logs, edges)
    elif isinstance(observables, str):
        observables = (observables,)
    obs = tuple(dict.fromkeys(word_name(parse(w, n)) for w in observables))
    missing = [w for w in obs if any(q.coverage(w).matches <= q.coverage(w).lost for q in logs)]
    if missing:
        raise Unsupported(missing)
    if engine == "auto":
        degrees = np.bincount(np.asarray(edges, dtype=int).ravel(), minlength=n)
        use_factor = (n >= 64 or max(degrees) > 5) and set(obs) <= set(diagnostic_words(n, edges))
    else:
        use_factor = engine in ("factor", "weighted")
    if engine == "likelihood":
        from .likelihood import TreeLikelihood

        prog = obj = TreeLikelihood(x, logs, edges=edges, **(likelihood_options or {}))
    elif use_factor:
        prog = IsingKernel(n, edges)
        weights = None
        if engine == "weighted":
            # Precision weighting is a proposal heuristic, not a confidence
            # statement. It ignores correlations on shared shots.
            def precision(q, w):
                a = q.coverage(w)
                shrunk = a.signed / (a.matches + 1)
                return (a.matches - a.lost) / max(0.05, 1.0 - shrunk**2)

            weights = np.array([[precision(q, w) for w in obs] for q in logs])
            weights /= weights.sum()
        obj = prog.match(x, logs, words=obs, weights=weights)
    else:
        prog = c.compile(obs, max_paths=max_paths)
        obj = prog.match(x, logs)
    # Keep observations and all candidate-fitting costs fixed. A second
    # start is inexpensive in the factor model. It protects against phase
    # wrapping and weakly informative input pairs, without using test labels.
    attempts = [Optimizer(obj, initial).run(steps)]
    if automatic and engine in ("weighted", "auto") and steps:
        attempts.append(Optimizer(obj, np.zeros(len(c.names))).run(steps))
    best = min(range(len(attempts)), key=lambda i: attempts[i].loss)
    if best:
        initial = np.zeros(len(c.names))
    fit = attempts[best]
    report = {
        "selected_start": best,
        "starts": len(attempts),
        "attempt_losses": [q.loss for q in attempts],
        "evaluations": sum(q.evaluations for q in attempts),
        "failed_steps": sum(q.rejected for q in attempts),
        "measurements": sum(q.n for q in logs),
        "calibration": sum(q.calibration_shots for q in logs),
        "lost_rows": sum(q.rows_with_loss for q in logs),
        "total": sum(q.cost for q in logs),
        "additional": 0,
        "objective": engine,
        "used_observables": len(obs) if engine != "likelihood" else None,
        "omitted_diagnostics": len(set(diagnostic_words(n, edges)) - set(obs))
        if engine != "likelihood"
        else None,
        "compiler": prog.stats(),
    }
    return Dynamics(c, fit, c.parameters(initial), obs, tuple(q.digest for q in logs), report)


def from_states(states):
    """Convert PennyLane-order pure product states to Bloch probes.

    Refuse entangled or unnormalized states. Reading an archived input
    statevector is the only exponential-size step in this adapter.
    """
    results = []
    for state in states:
        v = np.asarray(state, dtype=complex).ravel()
        if (
            len(v) < 2
            or len(v) & (len(v) - 1)
            or not np.all(np.isfinite(v))
            or abs(np.linalg.norm(v) - 1) > 2e-6
        ):
            raise ValueError("Expected normalized qubit statevectors")
        n = len(v).bit_length() - 1
        bloch = []
        for j in range(n):
            a, b = np.moveaxis(v.reshape((2,) * n), j, 0).reshape(2, -1)
            z = np.vdot(a, a).real - np.vdot(b, b).real
            h = 2 * np.vdot(a, b)
            q = np.array([h.real, h.imag, z])
            if abs(np.linalg.norm(q) - 1) > 5e-6:
                raise ValueError("Probe is not a product state")
            bloch.append(q / np.linalg.norm(q))
        results.append(bloch)
    return _check_inputs(results)


def kolkata(dataset, *, source="kolkata", strict_archive=True):
    """Read arrays or a loaded PennyLane Dataset. No download or Hamiltonian access."""

    def get(key):
        return dataset[key] if isinstance(dataset, dict) else getattr(dataset, key)

    x = from_states(get("training_states"))
    bits = get("shadow_meas")
    bases = get("shadow_bases")
    if len(bits) != 2 or len(bases) != 2 or x.shape != (2, 16, 3):
        raise ValueError("Expected two product probes and two sets of 16-wire shadows")
    logs = []
    for i in range(2):
        b, r = np.asarray(bits[i]), np.asarray(bases[i])
        if b.shape != r.shape or b.ndim != 2 or b.shape[1] != 16:
            raise ValueError("Kolkata layout")
        if strict_archive and b.shape[0] != 280500:
            raise ValueError("Expected 280,500 shots per probe")
        # Older providers sometimes store integral basis codes as floats.
        for a, high in [(b, 1), (r, 2)]:
            if a.dtype.kind not in "biuf" or not np.isin(a, np.arange(high + 1)).all():
                raise ValueError("Unexpected measurement encoding")
        logs.append(
            Shadows(
                b.astype(np.int8),
                r.astype(np.int8),
                source=f"{source}-{i}",
                run=f"{source}-input-{i}",
                provenance="external-unverified",
            )
        )
    return x, tuple(logs)


def load_kolkata(path):
    """Read only the three public numerical attributes. No pickled objects."""
    import h5py

    def array_list(h5, key):
        attr = h5[key]
        if isinstance(attr, h5py.Dataset):
            if attr.dtype.kind not in "biufc":
                raise ValueError("Non-numeric dataset")
            return attr[()]
        if set(attr.keys()) != {"0", "1"}:
            raise ValueError("Unexpected PennyLane list encoding")
        values = []
        for i in ("0", "1"):
            if not isinstance(attr.get(i, getlink=True), h5py.HardLink):
                raise ValueError("Expected a local array")
            a = attr[i]
            if not isinstance(a, h5py.Dataset) or a.dtype.kind not in "biufc":
                raise ValueError("Expected numeric arrays")
            values.append(a[()])
        return values

    with h5py.File(path, "r") as h:
        keys = ("training_states", "shadow_meas", "shadow_bases")
        for k in keys:
            if not isinstance(h.get(k, getlink=True), h5py.HardLink):
                raise ValueError("Expected local measurements")
        return kolkata({k: array_list(h, k) for k in keys}, source="kolkata")


def provenance(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()
