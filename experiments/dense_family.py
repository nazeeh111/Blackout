"""Every proper row/column deletion is quantum-inactive despite full support."""

import json
from pathlib import Path

from blackout.solver import certify, summary
from experiments.dense import restrictions
from verify import verify


def family(n):
    if n < 2:
        raise ValueError("need at least two settings")
    base = 2 * n
    w = base ** (n * (n - 2))
    m = []
    c = w
    for i in range(n):
        r = []
        for j in range(n):
            if i == j:
                r.append(w)
            elif j == (i + 1) % n:
                r.append(-w if not j else w)
            else:
                c //= base
                r.append(c)
        m.append(r)
    return m


def main():
    out = []
    for n in range(2, 5):
        m = family(n)
        c = certify(m)
        verify(c)
        if not c["advantage"]:
            raise ValueError("missing gain")
        total = 0
        for sub in restrictions(m):
            p = certify(sub)
            verify(p)
            total += 1
            if p["advantage"]:
                raise ValueError("counterexample", sub)
        item = {"n": n, "full": c, "strict_restrictions": total}
        print(n, total, summary(c), flush=True)
        out.append(item)
    Path("results/family.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
