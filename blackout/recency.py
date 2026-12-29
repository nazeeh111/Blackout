"""Last settled simultaneous launch as a public, indefinitely held observation.

Both teams get the same old class pair, own current class and previous
busy bit. Fees include quiet frames. No algorithm sees its opponent's head
at the frame of action. The reference online controller is separate.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from fractions import Fraction as F

from .dispatch import DEFAULT_FABRIC, Device, alternatives, best_local, group, local_cost
from .game import mass
from .noise import selective
from .online import timeline
from .solver import limits


def intervals(trace, start, stop):
    """Event sweep over the public signal. Intervals include idle frames."""
    if not 0 <= start < stop <= trace["windows"]:
        raise ValueError("invalid replay range")
    cursor, key = start, 9
    for t, _, x, y in trace["pairs"]:
        switch = t + trace["lag"]
        if switch >= stop:
            break
        if switch > cursor:
            yield cursor, switch, key
            cursor = switch
        key = 3 * (x // 2) + y // 2
    yield cursor, stop, key


def summary(trace, start, stop):
    """Chronological sufficient statistics for this declared controller class."""
    counts = Counter()
    events = trace["pairs"]
    p = 0
    while p < len(events) and events[p][0] < start:
        p += 1
    for a, b, h in intervals(trace, start, stop):
        quiet = b - a
        while p < len(events) and events[p][0] < b:
            t, _, x, y = events[p]
            if t < a:
                raise ValueError("events do not align with public intervals")
            counts[h, x, y] += 1
            quiet -= 1
            p += 1
        if quiet:
            counts[h, 6, 6] += quiet
    return counts


def anchor(mesh, prior):
    """If either type repeats, the anchored instructions avoid a collision."""
    plans = []
    for h in range(10):
        if h == 9:
            plans.append(prior[0])
            continue
        x, y = divmod(h, 3)
        plans.append(
            ([mesh[i // 2][y] for i in range(6)], [mesh[x][j // 2] * mesh[x][y] for j in range(6)])
        )
    return plans


def cost(selected, policy, ms, exposures, dev, availability, offer_stream):
    """Account for every eligible frame independently of either private cue."""
    n = sum(exposures)
    offered = availability * n if offer_stream else 0
    used = paired = delta = 0.0
    base = local_cost(ms, policy)
    for h in selected:
        x = ms[h]
        a, b = policy[h]
        p = selected[h]
        pair_miss = 0.0
        local_miss = 0
        for i, row in enumerate(x):
            for j, w in enumerate(row):
                if w == 0:
                    continue
                if w * a[i] * b[j] < 0:
                    local_miss += abs(w)
                r, s = p[i], p[6 + j]
                if type(r) is int and type(s) is int:
                    corr = r * s
                elif type(r) is list and type(s) is list:
                    corr = dev.contrast * (r[0] * s[0] + r[1] * s[1]) / (r[2] * s[2])
                else:
                    corr = 0.0
                pair_miss += (abs(w) - w * corr) / 2
        paired += mass(x) * availability
        used += exposures[h] * availability
        delta += (local_miss - pair_miss) * availability
    fee = used * dev.price + offered * dev.offer_price
    return dict(
        misses=base - delta, offers=offered, pairs=used, paired=paired, fees=fee, net=delta - fee
    )


def policy_bias(m, actions, v):
    result = F()
    for i, row in enumerate(m):
        a = actions[i]
        for j, w in enumerate(row):
            b = actions[len(m) + j]
            if type(a) is int and type(b) is int:
                result += w * a * b
            if type(a) is list and type(b) is list:
                result += w * v * F(a[0] * b[0] + a[1] * b[1], a[2] * b[2])
    return result


def _conditional_cap(ms, counts, v, conservative, dev, avail, proofs):
    out = []
    floor = feasible = noisy_lo = noisy_hi = F()
    classical_loss = 0
    savings = 0.0
    for g, m in enumerate(ms):
        w = mass(m)
        if not w:
            continue
        report = selective(m, v)

        c, q, r = limits(report["full"])
        # Use the more favorable rounded contrast for a ceiling only.
        # Charge a physical policy at the conservative endpoint. An
        # ordinary plan is always available if the contrast is marginal.
        attained = (1 + policy_bias(m, report["actions"], conservative) / w) / 2
        lower = max(c, attained)
        upper = F(report["upper"])
        floor += w * (1 - r)
        feasible += w * (1 - q)
        noisy_lo += w * (1 - upper)
        noisy_hi += w * (1 - lower)
        classical_loss += int(w * (1 - c))
        savings += max(0.0, float(w * (upper - c)) - dev.price * counts[g])
        row = dict(
            state=g,
            windows=counts[g],
            paired=w,
            local=int(w * (1 - c)),
            ideal_floor=float(w * (1 - r)),
            ideal_strategy=float(w * (1 - q)),
            noisy_floor=float(w * (1 - upper)),
            noisy_strategy=float(w * (1 - lower)),
            action="spin table" if attained > c else "local",
            selective="advantage" if lower > c else "tie" if upper == c else "unresolved",
        )
        if proofs:
            row["proof"] = report
        out.append(row)
    return dict(
        local=classical_loss,
        ideal_floor=str(floor),
        ideal_strategy=float(feasible),
        noisy_floor=str(noisy_lo),
        noisy_strategy=float(noisy_hi),
        contexts=out,
        max_net=avail * max(0.0, savings - sum(counts) * dev.offer_price),
    )


def recency(trace, dev=None, fabric=DEFAULT_FABRIC, *, allow_patch=True, proofs=False):
    """Common training, validation, gap and test ranges. Uniform offer model.

    Classical candidates share deployments with the hybrid. Lock hardware
    settings before testing. Hindsight capacity is calculated only afterward.
    """
    timeline(trace)
    dev = dev or Device()
    lag = trace["lag"]
    width = trace["windows"]
    n = len(trace["blocks"])
    cut1 = n // 2
    cut2 = max(cut1 + 1, min(n - 1, 5 * n // 7))
    if cut1 <= 1 or cut2 - cut1 <= 1 or width // n < lag:
        raise ValueError("need a spare full settlement block at each split")

    def first(block):
        return (block * width + n - 1) // n

    ranges = [(0, first(cut1 - 1)), (first(cut1), first(cut2 - 1)), (first(cut2), width)]
    train, val, test = [summary(trace, *r) for r in ranges]
    if any(
        not any(i < 6 and j < 6 and v for (_, i, j), v in split.items()) for split in (train, val, test)
    ):
        raise ValueError("need paired events in train, validation and test")
    deadline = 1000 * trace["deadline_ms"]
    delay = 1000 * trace["delay_ms"]
    frame = 1000 * trace["frame_ms"]
    if dev.launch_us > deadline:
        raise ValueError("launch time exceeds deadline")
    if delay + dev.launch_us <= deadline:
        return dict(
            protocol="current-message",
            misses=0,
            pairs=0,
            rule="announce A's row, choose +1 and the sign at B",
        )
    available = (
        min(1.0, dev.supply_hz * frame / 1e6) if dev.measure_us + dev.launch_us <= deadline else 0.0
    )
    t = F(str(dev.contrast)) * 10**9
    v = F(t // 1, 10**9)
    bound = F(-((-t) // 1), 10**9)
    all_candidates = []
    eligible = list(alternatives(fabric))
    winner = None
    for name, mesh in eligible if allow_patch else eligible[:1]:
        fm, fc = group(train, mesh)
        vm, vc = group(val, mesh)
        arms = {
            k: best_local(fm, k)[:10]
            for k in ("class only", "local memory", "history + prior", "shared history")
        }
        arms["anchor"] = anchor(mesh, arms["class only"])
        scores = {k: local_cost(vm, p) for k, p in arms.items()}
        kind = min(scores, key=scores.get)
        best = scores[kind]
        all_candidates.append(dict(patch=name, validation=scores))
        if winner is None or best < winner[0]:
            winner = best, name, mesh, kind, arms
    best, name, mesh, kind, arms = winner
    policy = arms[kind]
    fm, fc = group(train, mesh)
    vm, vc = group(val, mesh)
    candidates = {}
    fitted = {}
    if available:
        for g, m in enumerate(fm[:10]):
            if not mass(m):
                continue
            q = selective(m, v)
            if proofs:
                fitted[str(g)] = q
            savings = mass(m) * (F(q["lower"]) - F(q["local"]))
            if savings > F(str(dev.price)) * fc[g]:
                candidates[g] = q["actions"]
    proposal = cost(candidates, policy, vm, vc, dev, available, bool(candidates))
    subscribed = proposal["net"] > 0
    selected = candidates if subscribed else {}
    tm, tc = group(test, mesh)
    trial = cost(selected, policy, tm, tc, dev, available, subscribed)
    return dict(
        protocol="settled simultaneous launch",
        device=asdict(dev),
        fabric=fabric,
        train_actions=candidates,
        local_tables=policy,
        lag=lag,
        ranges=ranges,
        patch=name,
        policy=kind,
        validation=best,
        selection=all_candidates,
        train_gate=list(candidates),
        deployed_gate=list(selected),
        deployed_actions=selected,
        validation_gate=proposal,
        availability=available,
        contrast=dev.contrast,
        visibility_upper=str(bound),
        visibility_lower=str(v),
        fit_proofs=fitted,
        late_update=delay - (lag - 1) * frame + dev.launch_us <= deadline,
        paired=sum(map(mass, tm)),
        test_frames=sum(tc),
        local=local_cost(tm, policy),
        by_rule={k: local_cost(tm, p) for k, p in arms.items()},
        hybrid=trial,
        capacity=_conditional_cap(tm, tc, bound, v, dev, available, proofs),
    )
