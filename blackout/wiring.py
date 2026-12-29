"""Exact comparison with hypothetical preassigned non-signalling links.

This module simulates conditional distributions, not a physical device. Each
wing below is a local coroutine. No wing receives the other clock or setting.
"""

from random import Random


def layout(beats: int, budget: int) -> tuple[int, ...]:
    """Row lengths of a row-major prefix spending exactly budget off-diagonals."""
    if type(beats) is not int or not 2 <= beats <= 512:
        raise ValueError("choose 2..512 beats")
    if type(budget) is not int or not 0 <= budget <= beats * (beats - 1):
        raise ValueError("off-diagonal budget is outside the clock")
    full, tail = divmod(budget, beats - 1)
    lengths = [beats] * full
    if tail:
        lengths.append(tail + int(tail > full))
    return tuple(lengths + [0] * (beats - len(lengths)))


def constraint(left, right):
    """XOR of the two answers. Bits on each side alone remain uniform."""
    a, x, u = left
    b, y, v = right
    return ((1 - b) * u) ^ ((1 - a) * v) ^ (a * b * x * y)


def wing(lengths, call, setting):
    """Yield local queries, then an immediate answer at the designated beat.

    Queries after returning the answer still consume dummy endpoints. The
    coordinator only sends the setting bit into this generator at the call.
    """
    answer = 0
    for t, n in enumerate(lengths):
        active = int(t == call)
        bit = setting() if active else 0
        carry = 0
        for other in reversed(range(n)):
            carry = yield (t, other, (active, bit, carry))
        answer ^= carry
        if active:
            yield (t, None, answer)


def run(lengths, i, j, x, y, rng: Random, *, order="clock"):
    """Reference box referee. First endpoint can be on either wing."""
    k = len(lengths)
    if any(type(v) is not int or not 0 <= v < k for v in [i, j]):
        raise ValueError("bad call time")
    if type(x) is not int or type(y) is not int or x not in (0, 1) or y not in (0, 1):
        raise ValueError("settings must be bits")
    if order not in ("clock", "left", "right", "random"):
        raise ValueError("unknown sampling order")
    heights = tuple(sum(n > j0 for n in lengths) for j0 in range(k))
    if any(type(n) is not int or n < 0 or n > k for n in lengths) or any(
        a < b for a, b in zip(lengths, lengths[1:])
    ):
        raise ValueError("the layout must have nonincreasing lengths")
    pilots = [wing(lengths, i, lambda: x), wing(heights, j, lambda: y)]
    head = [next(g) for g in pilots]
    outputs = [None, None]
    pending = {}
    while any(head):
        live = [idx for idx in range(2) if head[idx] is not None]
        if order == "clock":
            side = min(live, key=lambda a: head[a][0])
        elif order == "random":
            side = rng.choice(live)
        else:
            side = live[0 if order == "left" else -1]
        t, other, local = head[side]
        bit = None
        if other is None:
            outputs[side] = local
        else:
            cell = (t, other) if side == 0 else (other, t)
            if cell in pending:
                earlier, coin = pending.pop(cell)
                bit = coin ^ (constraint(earlier, local) if side else constraint(local, earlier))
            else:
                bit = rng.getrandbits(1)
                pending[cell] = (local, bit)
        try:
            head[side] = pilots[side].send(bit)
        except StopIteration:
            head[side] = None
    if pending or None in outputs:
        raise RuntimeError("incomplete link ledger")
    return tuple(outputs)
