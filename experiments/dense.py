"""Exact audit of the worlds proposed by dense.cpp.

Each strict restriction is formed by retaining nonempty sets of rows and
columns, then using its own normalization. No assumptions about valid symmetry
reductions enter the final audit.
"""

import json
import sys
from itertools import product
from pathlib import Path

from blackout.algebra import bridge_rule
from blackout.solver import certify, summary
from blackout.switch import predict, with_edge
from verify import verify


def restrictions(m):
    n, k = len(m), len(m[0])
    for a, b in product(range(1, 1 << n), range(1, 1 << k)):
        if a + 1 == 2**n and b + 1 == 2**k:
            continue
        yield [
            [w for j, w in enumerate(row) if (b >> j) & 1] for i, row in enumerate(m) if (a >> i) & 1
        ]


def confirm(m):
    c = certify(m)
    verify(c)
    return c


def main():
    winner = [[52, 18, 70], [4, -10, 2], [4, -10, 65]]
    if len(sys.argv) > 1:
        proposals = [r for r in Path(sys.argv[1]).read_text().splitlines() if r.startswith("best ")]
        last = list(map(int, proposals[-1].split()[-1].rstrip(",").split(",")))
        winner = [last[i : i + 3] for i in range(0, len(last), 3)]
    result = {"edit": [0, 0], "rule": predict(winner, 0, 0)}
    for k, s in (("hot", 1), ("cold", -1)):
        h = with_edge(winner, 0, 0, s * winner[0][0])
        c = confirm(h)
        print(k, summary(c), result["rule"], flush=True)
        assert c["advantage"] == (k == "hot")
        sub = [confirm(g) for g in restrictions(h)]
        bad = [d for d in sub if d["advantage"]]
        print(len(sub), "strict rectangles.", len(bad), "violations.", flush=True)
        assert len(sub) == 48 and not bad
        result[k] = {"full": c, "proper": sub}
    assert result["rule"]["neutral"]
    Path("results/dense.json").write_text(json.dumps(result, indent=2) + "\n")
    backbone = [[3, 0, 1], [3, 3, 0]]
    moved = []
    for i, j in [(0, 1), (1, 2)]:
        d = bridge_rule(backbone, i, j, 1)
        c = confirm(with_edge(backbone, i, j, -1))
        print(i, j, d, summary(c), flush=True)
        moved.append({"add": [i, j], "rule": d, "proof": c})
    Path("results/move.json").write_text(json.dumps(moved, indent=2) + "\n")


if __name__ == "__main__":
    main()
