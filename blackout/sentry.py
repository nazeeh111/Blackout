"""A small, abstaining decision interface for experiment consumers.

No actuator or network calls. The compiler accepts a verified one-round witness.
The resulting local controllers contain only their own cue tables. A comparison
assumes a trusted symmetric-contrast pair model and zero missed deadlines if
the threshold is met. Times and costs must have matching units.
"""

from __future__ import annotations

from fractions import Fraction as F

from verify import verify


def rational(value):
    if type(value) not in (str, int, float) or len(str(value)) > 64:
        raise ValueError("use bounded decimal parameters")
    text = str(value)
    if "e" in text.lower() and abs(float(text)) > 1e30:
        raise ValueError("value out of bounds")
    if "e" in text.lower():
        power = text.lower().split("e")[-1]
        if len(power) > 4 or abs(int(power)) > 90:
            raise ValueError("exponent out of range")
    x = F(text)
    if x < 0 or x > 10**30:
        raise ValueError("value out of bounds")
    return x


def compile_routes(
    certificate, *, visibility, price, delay_us, deadline_us, measure_us, launch_us, herald
):
    """One public precommitment. Do not pass present inputs to this function."""
    verify(certificate)
    if type(herald) is not bool:
        raise ValueError("specify an explicit public herald bit")
    v, cost, lag, deadline, measurement, launch = map(
        rational, (visibility, price, delay_us, deadline_us, measure_us, launch_us)
    )
    if v > 1 or cost > 1:
        raise ValueError("contrast and per-trial price must be in [0,1]")
    local = certificate["classical"]
    m = certificate["matrix"]
    vec = certificate["axes"]
    n = len(m)
    qbias = F(0)
    for i, r in enumerate(m):
        u, t, d = vec[i]
        for j, w in enumerate(r):
            x, y, z = vec[n + j]
            qbias += w * F(u * x + t * y, d * z)
    cap = F(local["won"], local["total"])
    pair = (1 + v * qbias / local["total"]) / 2
    method = "local"
    if launch > deadline:
        reason = "even local response misses the deadline"
        method = "abstain"
    elif lag + launch <= deadline:
        reason = "a current input can arrive by the deadline"
        method = "message"
    elif not herald:
        reason = "no pair confirmed before input"
    elif measurement + launch > deadline:
        reason = "readout misses the deadline"
    elif pair - cost <= cap:
        reason = "insufficient modeled advantage"
    else:
        reason = "certified strategy clears the model threshold"
        method = "pair"
    a = {"type": method, "wing": "A", "size": n}
    b = {"type": method, "wing": "B", "size": len(m[0])}
    if method == "local":
        a["sign"] = local["left"]
        b["sign"] = local["right"]
    elif method == "pair":
        a["axis"] = vec[:n]
        b["axis"] = vec[n:]
    elif method == "message":
        a["send"] = "row"
        a["sign"] = [1] * n
        b["by_received_row"] = [[1 if x >= 0 else -1 for x in r] for r in m]
    return {
        "format": "blackout.advice/1",
        "mode": method,
        "reason": reason,
        "classical": str(cap),
        "modeled_pair": str(pair),
        "unit_price": str(cost),
        "gain_after_price": str(pair - cost - cap),
        "expected_pair_rate": float(pair),
        "net_difference_pp": float(100 * (pair - cost - cap)),
        "resource_limit": int(method == "pair"),
        "controllers": [a, b],
        "assumptions": {
            "herald": herald,
            "visibility": str(v),
            "delay_us": str(lag),
            "deadline_us": str(deadline),
            "measure_us": str(measurement),
            "launch_us": str(launch),
        },
    }


def respond(controller, cue, *, announced_row=None):
    """Stateless pure inference. A measurement request is not a simulated outcome."""
    if type(cue) is not int or not 0 <= cue < controller["size"]:
        raise ValueError("bad local cue")
    mode = controller["type"]
    if mode != "message" and announced_row is not None:
        raise ValueError("cross-wing information forbidden")
    if mode == "abstain":
        return {"action": "abstain"}
    if mode == "pair":
        return {"measure": controller["axis"][cue]}
    if mode == "message" and controller["wing"] == "B":
        rules = controller["by_received_row"]
        if type(announced_row) is not int or not 0 <= announced_row < len(rules):
            raise ValueError("need the current announcement")
        return {"burn": rules[announced_row][cue]}
    if mode == "local" or mode == "message" and controller["wing"] == "A":
        answer = {"burn": controller["sign"][cue]}
        if mode == "message":
            answer["send"] = cue
        return answer
    raise ValueError("unknown policy")
