# Exactly how many fixed links?

An answer for a hypothetical resource helps separate two reasons a coordination scheme might fail. The required time pair may be missing altogether. Or the resource may obey the additional restrictions of quantum mechanics. A perfect non-signalling device is a mathematical control that need not be realizable in nature. The following construction uses those stronger devices.

## Result

Use the [clock contract](theory.md#4-why-adaptive-time-matters). Choose $I,J$ uniformly among the $k(k-1)$ distinct ordered time pairs. Give each wing arbitrary classical memory and no communication. Supply independent boxes queried at **preassigned** pairs of beats with a fixed number $m$ of off-diagonal boxes and free same-beat boxes. Each single-use box takes one local input from each party and returns a local output whose marginal distribution is independent of the remote input. Outputs are available immediately at their assigned local beats, including when the other side's input arrives later.

For $0\le m\le k(k-1)$, the exact optimal success probability with these resources is

$$\frac34+\frac{m}{4k(k-1)}.$$

For completeness, condition on shared classical randomness. At any uncovered pair of call times, sample the histories strictly before the respective calls. A box with only one endpoint in this prefix uses its no-signalling marginal. Boxes with both endpoints in the prefix use their joint law. Sequential local wirings with crossed orders are well defined by sampling all of one side's prefix from marginals, then the other's from the applicable conditional laws. For completed boxes the product of these factors recovers the joint probability. The histories are independent of both fresh bits. Given both histories, partners of earlier queries can be sampled by conditional local laws. All other boxes at the two calls use fresh marginals. No remaining box links both calls. Hence conditional on this classical information the answers have a local model. They win at most $3/4$. At most $m$ time pairs can have a direct link, and each can score at most one. This gives the upper bound.

## A wiring that attains the upper bound

Use one box at each cell of a left-justified array whose row lengths decrease weakly. To obtain any budget $m>0$, take the row-major prefix of the square through the $m$th off-diagonal cell, including diagonals passed along the way. At full budget the implementation also includes the last free diagonal, filling the square. Use no cells for zero. Such an array has no holes within either the rows or columns. All choices are fixed in advance.

Write $r_{ij},s_{ij}$ for the two output bits at an occupied cell. Nova visits her row at time $i$, from right to left. Sol visits his column at time $j$, from bottom to top. They use the binary addition operation XOR, written $\oplus$. Beyond the array a missing output means zero.

- Nova submits a call flag $a=[i=I]$, her fresh bit $x$ if active, and the just-obtained value $u=r_{i,j+1}$ from the right.
- Sol submits $b=[j=J]$, his fresh bit $y$ if active, and $v=s_{i+1,j}$ from below.
- Inactive setting bits are set to zero. The box returns individually uniform bits satisfying

$$r_{ij}\oplus s_{ij}=(1-b)u\oplus(1-a)v\oplus abxy.$$

This is a valid non-signalling conditional law because either output alone is a fair coin for every pair of local inputs. At two active inputs it implements a perfect CHSH box. It cannot be implemented exactly using quantum measurements. Fresh randomness for each box is independent. [Allcock et al.](https://arxiv.org/abs/0908.1496) give background on wirings of nonlocal boxes.

At her call, Nova answers the XOR of the leftmost outputs of the rows so far. Sol answers the XOR of the topmost outputs of the columns so far. Empty rows or columns contribute zero. The agents need no predictions about later calls.

**Cancellation.** XOR the cell identities over the occupied part of the prefix $i\le I,j\le J$. Every $r$ except the first in a row appears twice. It appears at its own cell, then as the right neighbor of a cell with $j<J$. A neighbor beyond the prefix at $j=J$ is suppressed by $b=1$. The same cancellation holds vertically for $s$. All surviving boundary terms are precisely the pilots' answers. Their parity is $xy$ if the call cell is occupied, and zero otherwise. This holds on every sample path. Thus covered pairs win with certainty and uncovered pairs win on three out of four settings, as required.

In a 16-beat game, 99 off-diagonal boxes reach $273/320$ and 100 reach $41/48$. The held pair scores strictly between them. **One hundred is the exact minimum to match or exceed the ideal stored-pair score** for this uniform clock with free diagonal resources. A shared initial coin can lower the score to any value in that interval. The construction also attains the bound for a weighted clock whenever an optimal occupied set including every positive-mass free diagonal can have the stated shape, with zero-weight free diagonals omitted where needed. General weighted clocks require care.

## How to test the mechanism

[The simulator](../blackout/wiring.py) uses separate generator functions for the pilots. A central referee answers whichever endpoint is queried first from its fair marginal. It saves that one local query and outcome. The second endpoint receives the unique response consistent with the defining relation. The first pilot never sees this response. This is a simulation of a joint distribution. A real processor cannot be assumed to supply these perfect devices.

The [independent checker](../verify_memory.py) uses a separate symbolic calculation. Each cell's output on the left is a distinct formal bit. All equality checks include the entire resulting mask, testing cancellation for every assignment of those bits at once. The [physical comparison](memory.md) derives a different upper bound for quantum supplies, even with arbitrarily many assigned links.
