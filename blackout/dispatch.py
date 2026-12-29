"""Trace replay in a two-lane row/column reservation mesh.

The local route menu for class x on A traverses row x. The menu for y on
B traverses column y. Both need one capacity-one lane at their intersection.
One patch swaps the two connectors at one crossing. Nothing observes a remote
current class until after commitment unless the classical wait policy can.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass

from .game import classical, mass, matrix
from .solver import learn
from .switch import with_edge
from .trace import validate

DEFAULT_FABRIC = ((-1, 1, 1), (1, -1, 1), (1, 1, -1))


@dataclass(frozen=True)
class Device:
    visibility: float = 0.97
    readout: float = 0.01
    hold_us: float = 10
    coherence_us: float = 1000
    supply_hz: float = 2
    launch_us: float = 500
    measure_us: float = 40
    price: float = 0
    offer_price: float = 0

    def __post_init__(self):
        if any(
            type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1e15
            for v in asdict(self).values()
        ):
            raise ValueError("finite nonnegative costs required")
        if self.visibility > 1 or self.readout > 0.5 or self.coherence_us <= 0:
            raise ValueError("invalid device")

    @property
    def contrast(self):
        return (
            self.visibility * (1 - 2 * self.readout) ** 2 * math.exp(-self.hold_us / self.coherence_us)
        )


def alternatives(fabric):
    matrix(fabric)
    if len(fabric) != 3 or len(fabric[0]) != 3 or any(abs(w) != 1 for r in fabric for w in r):
        raise ValueError("fabric must be 3 by 3, with entries 1 or -1")
    yield "as built", fabric
    for i, row in enumerate(fabric):
        for j, w in enumerate(row):
            yield f"{i + 1},{j + 1}", with_edge(fabric, i, j, -w)


def merge(blocks):
    c = Counter()
    for block in blocks:
        for g, i, j, w in block:
            c[g, i, j] += w
    return c


def census(data):
    return {
        "windows": sum(data.values()),
        "paired": sum(w for (_, i, j), w in data.items() if max(i, j) < 6),
        "bundles": sum(w * ((i < 6) + (j < 6)) for (_, i, j), w in data.items()),
    }


def group(data, fabric):
    groups = [[[0] * 6 for _ in range(6)] for _ in range(16)]
    count = [0] * 16
    for (g, i, j), w in data.items():
        count[g] += w
        if max(i, j) < 6:
            groups[g][i][j] = w * fabric[i // 2][j // 2]
    return groups, count


def pool(ms, class_only=False):
    size = 3 if class_only else 6
    step = 6 // size
    h = [[0] * size for _ in range(size)]
    for m in ms:
        for i, r in enumerate(m):
            for j, w in enumerate(r):
                h[i // step][j // step] += w
    return h


def loss(m, a, b):
    return sum(abs(w) for i, r in enumerate(m) for j, w in enumerate(r) if w * a[i] * b[j] < 0)


def best_local(ms, kind):
    """Each policy maps local (class, previous busy) and delayed public code to +/-."""
    if kind == "shared history":
        back = classical(pool(ms, True))
        prior = ([x for x in back.left for _ in range(2)], [x for x in back.right for _ in range(2)])
        out = []
        for m in ms:
            b = classical(m)
            out.append((b.left, b.right) if mass(m) else prior)
        return out
    if kind == "history + prior":
        z = pool(ms)
        size = max(1, mass(z))
        out = []
        for m in ms:
            # 64 paired pseudo-observations from the training pool.
            smoothed = [[x * size + 64 * y for x, y in zip(u, v)] for u, v in zip(m, z)]
            b = classical(smoothed)
            out.append((b.left, b.right))
        return out
    if kind == "local memory":
        b = classical(pool(ms))
        return [(b.left, b.right)] * 16
    if kind == "class only":
        b = classical(pool(ms, True))
        return [([x for x in b.left for _ in range(2)], [x for x in b.right for _ in range(2)])] * 16
    raise ValueError("unknown policy")


def local_cost(ms, policy):
    return sum(loss(m, *ab) for m, ab in zip(ms, policy))


def empirical_oracle(ms):
    """Hindsight lower bound on misses for this *finite* local information model."""
    return sum(mass(m) - classical(m).won for m in ms)


def quantum_plan(ms, count, device):
    """Precommit each public code to use a herald or stay local, before seeing either class."""
    plan = []
    for g, m in enumerate(ms):
        w = mass(m)
        if not w:
            plan.append(None)
            continue
        v, a, b, _ = learn(m, seed=43 + g, restarts=3, steps=95, tol=1e-11)
        qloss = w * (0.5 - device.contrast * (v - 0.5))
        # Compare to the best classical table on the same training data.
        can_help = qloss + count[g] * device.price < w - classical(m).won - 1e-8
        plan.append((a, b) if can_help else None)
    return plan


def evaluate(ms, count, policy, plan, device, fraction):
    saved = used = paired = 0.0
    base = local_cost(ms, policy)
    for g, (m, choice) in enumerate(zip(ms, plan)):
        if choice is None:
            continue
        a, b = choice
        expected = sum(
            (abs(w) - device.contrast * w * math.cos(a[i] - b[j])) / 2
            for i, row in enumerate(m)
            for j, w in enumerate(row)
        )
        saved += fraction * (loss(m, *policy[g]) - expected)
        used += fraction * count[g]
        paired += fraction * mass(m)
    # A subscribed pair stream charges even for unused offers.
    offers = sum(count) * fraction if any(q is not None for q in plan) else 0.0
    cost = used * device.price + offers * device.offer_price
    return dict(
        misses=base - saved,
        pairs=used,
        paired_uses=paired,
        offers=offers,
        delta=saved,
        net=saved - cost,
        cost=cost,
    )


def wait_plan(mesh):
    return {"protocol": "current-message", "left": 1, "right_by_announced_row_and_column": mesh}


def wait_cost(data, mesh, plan):
    """Evaluate the executable waiting policy on the observed launch table."""
    decisions = plan["right_by_announced_row_and_column"]
    return sum(
        w
        for (_, i, j), w in data.items()
        if i < 6 and j < 6 and plan["left"] * decisions[i // 2][j // 2] * mesh[i // 2][j // 2] < 0
    )


def replay(
    trace, device=None, fabric=DEFAULT_FABRIC, *, allow_patch=True, include_plan=False, guard_blocks=0
):
    """Train on a prefix, select one topology and policy on validation, then freeze.

    The crossbar oracle and empirical upper envelope do not select either policy.
    """
    if device is None:
        device = Device()
    validate(trace)
    blocks = trace["blocks"]
    n = len(blocks)
    u = max(1, n // 2)
    v = max(u + 1, min(n - 1, 5 * n // 7))
    if type(guard_blocks) is not int or not 0 <= guard_blocks < min(u, v - u):
        raise ValueError("gap consumes an entire fitting period")
    guard_frames = min(
        sum(w for block in blocks[j - guard_blocks : j] for _, _, _, w in block) for j in (u, v)
    )
    if guard_blocks and guard_frames < trace["lag"]:
        raise ValueError("gap is shorter than the message delay")
    fit, val, test = (
        merge(b) for b in (blocks[: u - guard_blocks], blocks[u : v - guard_blocks], blocks[v:])
    )
    info = census(test)
    if not census(fit)["paired"] or not census(val)["paired"] or not info["paired"]:
        raise ValueError("need paired launches in train, validation and test")
    deadline = trace["deadline_ms"] * 1000
    frame = trace["frame_ms"] * 1000
    delay = trace["delay_ms"] * 1000
    if device.launch_us > deadline:
        raise ValueError("even an uncontested launch exceeds the deadline")
    wait_allowed = delay + device.launch_us <= deadline
    # When an extra historical frame arrives before the cutoff, our snapshot
    # comparator is incomplete. Never certify deployment against it.
    late_update = delay - (trace["lag"] - 1) * frame + device.launch_us <= deadline and not wait_allowed
    ok = device.measure_us + device.launch_us <= deadline and not wait_allowed
    fraction = min(1, device.supply_hz * frame / 1e6) if ok else 0
    best_c = best_q = None
    report = []
    choices = list(alternatives(fabric))
    if not allow_patch:
        choices = choices[:1]
    for label, mesh in choices:
        fm, fc = group(fit, mesh)
        vm, vc = group(val, mesh)
        tm, tc = group(test, mesh)
        models = []
        for kind in ("class only", "local memory", "history + prior", "shared history"):
            policy = best_local(fm, kind)
            models.append((local_cost(vm, policy), kind, policy, local_cost(tm, policy)))
        # Fixed list order, never test loss, breaks ties.
        vcmin, kind, local, cmiss = min(models, key=lambda p: p[0])
        plan = quantum_plan(fm, fc, device) if fraction else [None] * 16
        vq = evaluate(vm, vc, local, plan, device, fraction)
        tq = evaluate(tm, tc, local, plan, device, fraction)
        empirical = empirical_oracle(tm)
        item = dict(
            patch=label,
            selected_classical=kind,
            validation=vcmin,
            validation_net=vq["net"],
            test_by_class={kind_: miss for _, kind_, _, miss in models},
            test=cmiss,
            empirical_floor=empirical,
            with_pair=tq,
            uses_codes=[i for i, p in enumerate(plan) if p is not None],
        )
        report.append(item)
        if best_c is None or vcmin < best_c[0]:
            best_c = (vcmin, item, mesh, local)
        for p, net in (([None] * 16, 0), (plan, vq["net"])):
            if best_q is None or vcmin - net < best_q[0]:
                best_q = (vcmin - net, item, mesh, local, p)
    _, ci, cm, cp = best_c
    _, qi, qm, qp, pair = best_q
    test_cost = evaluate(*group(test, qm), qp, pair, device, fraction)
    classical = ci["test"]
    floor = min(d["empirical_floor"] for d in report)
    if wait_allowed:
        classical = floor = wait_cost(test, cm, wait_plan(cm))
        test_cost.update(
            misses=wait_cost(test, qm, wait_plan(qm)), delta=0, net=0, pairs=0, paired_uses=0
        )
    savings = classical - test_cost["misses"]
    net = savings - test_cost["cost"]
    oracle_delta = floor - test_cost["misses"] - test_cost["cost"]
    daily = []
    for block in blocks[v:]:
        d = merge([block])
        c = local_cost(group(d, cm)[0], cp)
        t = evaluate(*group(d, qm), qp, pair, device, fraction)
        daily.append(0 if wait_allowed else c - t["misses"] - t["cost"])
    if wait_allowed:
        reason = "wait for current message"
    elif late_update:
        reason = "incomplete comparator, extra history available before deadline"
    elif not ok:
        reason = "measurement too slow"
    elif not fraction:
        reason = "no supply"
    elif test_cost["offers"] == 0:
        reason = "validation kept pairs off"
    elif net <= 0:
        reason = "no net saving"
    elif oracle_delta <= 0:
        reason = "gain does not clear the empirical local envelope"
    else:
        reason = "model clears the restricted empirical envelope"
    output = {
        "format": "blackout.replay/1",
        "device": asdict(device),
        "contrast": device.contrast,
        "trace": {k: t for k, t in trace.items() if k != "blocks"},
        "split": [u, v - u, n - v],
        "fit_guard_blocks": guard_blocks,
        "fit_guard_frames": guard_frames,
        "selection": "offline, no settlement gap"
        if not guard_blocks
        else "held-out gap before validation and test",
        "candidate_information": "snapshot, no current message",
        "test": info,
        "available_fraction": fraction,
        "can_wait": wait_allowed,
        "late_update": late_update,
        "patch_allowed": allow_patch,
        "classical": {
            "patch": ci["patch"],
            "policy": "current message" if wait_allowed else ci["selected_classical"],
            "misses": classical,
            "empirical_floor": floor,
        },
        "hybrid": {"patch": qi["patch"], **test_cost},
        "saved": savings,
        "net": net,
        "net_vs_floor": oracle_delta,
        "block_net": daily,
        "verdict": reason,
        "unrestricted_rewire_misses": 0,
        "candidates": report,
    }
    if wait_allowed:
        output["policies"] = wait_plan(cm)
    elif include_plan:
        output["policies"] = {
            "protocol": "snapshot",
            "classical": cp,
            "hybrid_fallback": qp,
            "pair_angles": pair,
            "classical_mesh": cm,
            "hybrid_mesh": qm,
        }
    return output
