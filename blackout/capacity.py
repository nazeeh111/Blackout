"""Hindsight limits for a fixed topology. No validation outcomes choose the policy."""

from fractions import Fraction as F

from .dispatch import DEFAULT_FABRIC, Device, alternatives, group, merge
from .game import mass
from .solver import certify, limits
from .trace import validate


def capacity(trace, device=None, fabric=DEFAULT_FABRIC, *, patch="as built", witnesses=True):
    """Compile per-context classical and quantum comparisons for the empirical test mix.

    Price and visibility assume all active gates make unbiased measurements on
    a Bell pair. Only the ideal unrestricted floor is device independent.
    """
    if device is None:
        device = Device()
    validate(trace)
    choices = dict(alternatives(fabric))
    if patch not in choices:
        raise ValueError("choose 'as built' or row,column starting at 1")
    blocks = trace["blocks"]
    n = len(blocks)
    cut = max(n // 2 + 1, min(n - 1, 5 * n // 7))
    ms, counts = group(merge(blocks[cut:]), choices[patch])
    deadline = 1000 * trace["deadline_ms"]
    delay = 1000 * trace["delay_ms"]
    frame = 1000 * trace["frame_ms"]
    if device.launch_us > deadline:
        raise ValueError("launch misses even without contention")
    if delay + device.launch_us <= deadline:
        return {"decision": "current message is sufficient", "local_misses": 0, "available_net": 0}
    if delay - (trace["lag"] - 1) * frame + device.launch_us <= deadline:
        return {"decision": "extra public history before cutoff, insufficient information"}
    supply = (
        min(1, device.supply_hz * trace["frame_ms"] / 1000)
        if device.measure_us + device.launch_us <= deadline
        else 0
    )
    local = 0
    floor = F()
    achievable = F()
    net = 0.0
    rows = []
    for g, m in enumerate(ms):
        w = mass(m)
        if not w:
            continue
        witness = certify(m)
        c, lo, hi = limits(witness)
        lost = int(w * (1 - c))
        lower = w * (1 - hi)
        upper = w * (1 - lo)
        local += lost
        floor += lower
        achievable += upper
        noise_miss = w * (0.5 - device.contrast * (float(lo) - 0.5))
        priced = lost - noise_miss - device.price * counts[g]
        net += max(0.0, priced)
        item = {
            "public_code": g,
            "windows": counts[g],
            "paired": w,
            "classical_misses": lost,
            "quantum_floor": str(lower),
            "feasible_ideal_misses": float(upper),
            "feasible_noisy_misses": noise_miss,
            "net_at_full_supply_before_offer_fee": priced,
            "needed_contrast": (
                (lost * -1 + w / 2 + device.price * counts[g]) / (w * (float(lo) - 0.5))
                if lo > F(1, 2)
                else None
            ),
        }
        if witnesses:
            item["witness"] = witness
        rows.append(item)
    if not rows:
        raise ValueError("no paired test events")
    return {
        "format": "blackout.capacity/1",
        "scope": "Hindsight optimization for a fixed empirical law. No deployment claim.",
        "patch": patch,
        "test_start_block": cut,
        "local_misses": local,
        "ideal_quantum_floor": str(floor),
        "ideal_quantum_feasible_misses": float(achievable),
        "available_net": supply * max(0.0, net - sum(counts) * device.offer_price),
        "offered_fraction": supply,
        "effective_contrast": device.contrast,
        "contexts": rows,
    }
