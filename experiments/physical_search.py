"""Search over integer I/Q field amplitudes and exogenous weather.

The generator sees a cheap *proxy* policy. The released hard controller is
learned from fresh flights after the search. Physics and controls are recomputed.
"""

import json
from copy import deepcopy
from pathlib import Path
from random import Random

from blackout.game import edge_list, mass
from blackout.pulses import fixed_ns, fresh_ns, geometry, instrument
from blackout.solver import learn


def proxy(w):
    m = instrument(w)
    W = mass(m)
    # A restricted four-setting probe. All delayed echoes on the first two
    # previews reuse that preview's result, with a local polarity correction.
    u = [[0] * 4 for _ in range(4)]
    for i, j, x in edge_list(m):
        if i == 6 or j == 6:
            continue
        a = i // 3 if i < 6 else i - 5
        b = j // 3 if j < 6 else j - 5

        def orient(k, side):
            if k >= 6:
                return 1
            r, s = w[side][k]
            v, t = w[side][k // 3 * 3]
            return 1 if r * v + s * t >= 0 else -1

        u[a][b] += x * orient(i, "a") * orient(j, "b")
    quality = 0.5 + (learn(u, restarts=1, steps=14, tol=1e-8)[0] - 0.5) * mass(u) / W
    return quality - max(max(fixed_ns(m).values()), fresh_ns(m)) / W


def generate(seed=4309, rounds=24, batch=32):
    rng = Random(seed)
    best = []
    history = []
    for step in range(rounds):
        group = []
        for i in range(batch):
            if not best or rng.random() < 0.07:
                w = geometry()
                amp = rng.randrange(3, 25)
                for side in ("a", "b"):
                    for k in (0, 3, 7, 8):
                        w[side][k] = [x * amp for x in w[side][k]]
                d = rng.randint(2, 7)
                a = rng.randint(3, 16)
                w["exposure"] = [[d, d, a], [d, d, a], [a, a, d]]
            else:
                w = deepcopy(rng.choice(best)[1])
            for _ in range(rng.randint(1, 3)):
                if rng.random() < 0.14:
                    r = rng.choice(w["exposure"])
                    j = rng.randrange(3)
                    r[j] = max(1, r[j] + rng.choice((-1, 1)))
                else:
                    key = rng.choice(("a", "b"))
                    r = w[key][rng.choice([0, 3, 7, 8])]
                    j = rng.randrange(2)
                    r[j] += rng.randint(-13, 13)
            group.append((proxy(w), w))
        best = sorted(best + group, key=lambda z: -z[0])[:7]
        history.append(best[0][0])
    return {"seed": seed, "rounds": rounds, "batch": batch, "history": history, "world": best[0][1]}


if __name__ == "__main__":
    asset = generate()
    print(asset, flush=True)
    Path("results/physical.json").write_text(json.dumps(asset, indent=2) + "\n")
