# False dawn · changing the joint clock

How can an experiment isolate the value of quantum storage without changing either station's local load? Let both stations keep exactly the same distribution of deadlines. Change only **which times occur together**. In one world, perfect coordination at the quantum limit needs no storage at the stations. In the other, unlimited fresh independent entangled systems cannot reach that limit.

This note proves a bound for a bipartite timing graph, gives an exactly solvable family and poses the choice of an experimental schedule as a small linear program. The [independent checker](../verify_design.py) uses integer fractions and has no solver dependency. These are proposed mathematical results, subject to the [quantum memory proof](memory.md) and the stated experimental assumptions. We have no physical timing run or priority claim.

## 1. Clock model

There are $n$ local instants on the left and $k$ on the right. The clock coordinates need not have the same physical origin. A referee draws one cell $(i,j)$ of a nonnegative table $P$, normalized to sum to one. A station can know its own time. At its call it receives a fresh, fair local bit. The bits are independent of one another even conditional on both times and every pre-existing system and random seed. Both outputs must be committed immediately. There are no messages. The team needs matching outputs except on two 1 bits, when it needs a split. Any later audit is outside the game.

The stored-pair team starts with a single Bell pair and can keep each half until its call. The fresh team receives a **tensor product across the fixed links**, conditional on a shared classical seed independent of both clocks. Each link connects one prescheduled arrival on each side. Allow arbitrarily large finite systems per link and joint measurements within a local instant. Each station can retain only classical records between its own instants. In particular a physical switch cannot direct the other half to where the actual call came. See [the resource assumptions](memory.md#1-contract).

Let $d=(\sqrt2-1)/4$, about 0.10355. In every cell, the best ordinary success is $3/4$, and the ideal stored pair reaches $3/4+d$ with the same two local measurements throughout. Sharing a seed cannot change the former, even when the times are correlated. The team can condition on a cell before bounding its score, since the private bits remain fresh.

## 2. Both clocks impose constraints

Write $p_{ij}$ for the conditional success of a fixed fresh strategy. On occupied cells let $z_{ij}=\max(0,p_{ij}-3/4)/d$. Use zero off the support. Then

$$\sum_j z_{ij}\le1,\qquad \sum_i z_{ij}\le1.$$

For each fixed $i$, grant Nova unrestricted local processing across all her halves. Group the partners arriving at Sol by time $j$. The independent-block assumption of the [variance argument](memory.md#4-spending-that-variance-only-once) holds. The proof bounds **each** excess by a nonnegative quantity proportional to the budget of that slot, and the budgets sum to at most one. Taking positive parts is legitimate. Equivalently, restrict to those $j$ with positive excess and apply the one-sided result under their uniform distribution, with the same devices and tables. The observations given a cell are unchanged. This gives the first constraint. Swap the stations for the second. Average over seeds using convexity of the positive part.

Consequently the fresh score is bounded by

$$ \tfrac34+d\,M(P),\qquad M(P)=\max_{z\ge0}\sum_{ij} P_{ij}z_{ij} $$

under these row and column constraints. This is a maximum-weight bipartite matching. To see why fractional entries do not improve it, pad to a square and fill unused row and column capacities by a nonnegative matrix. Equal total slack allows this. The result is doubly stochastic. For any subset of rows, the sum of their entries requires at least as many adjacent columns. Hall's theorem gives a positive perfect matching. Subtract the minimum entry on that permutation and repeat after normalization until all mass is exhausted. The resulting mixture of permutations has at least the original value, as payoffs are nonnegative. Extra assignments on zero-weight edges are harmless.

There is also an immediate upper certificate. Give every row a nonnegative price $u_i$ and every column $v_j$, with $u_i+v_j\ge P_{ij}$. Multiplying by $z$ and adding gives $M(P)\le\sum_i u_i+\sum_j v_j$. A matching or fractional allocation of equal weight proves tightness of this **relaxation**. Achieving it by physical devices requires an additional construction.

## 3. The same two clocks tell opposite stories

Choose any $m\ge1$ and local labels $0,1,\ldots,m$. The player sees these numbered starting at one. Each clock lands on 0 with probability $1/2$ and on any particular other label with probability $1/(2m)$.

| Joint law | Best ordinary | Best fresh independent links | Ideal stored pair |
|---|---:|---:|---:|
| Aligned | 75% | $3/4+d$ | $3/4+d$ |
| Crossed | 75% | $3/4+d/m$ | $3/4+d$ |

**Aligned.** Put the two histograms on the diagonal. Preassign a Bell pair to each diagonal cell and measure the appropriate pair. A perfect score in the sense of reaching the quantum optimum needs no station to keep a qubit between calls.

**Crossed.** Draw uniformly from the $2m$ pairs $(0,j),(i,0)$ with $1\le i,j\le m$. This is a pair of disjoint stars. At most one edge per star can enter a matching. Two are feasible, so $M=1/m$. Just bounding the two wings separately by their timing guess probabilities gives the weaker $(m+1)/(2m)$.

**Attainment.** Use one Bell pair on the edge from the hub to the earliest leaf of each star. A station knows whether it is a hub or a leaf from its own deadline. At a hub use $Z,X$ according to the bit. If called at the earliest leaf, measure $(Z+X)/\sqrt2$ or $(Z-X)/\sqrt2$. Otherwise measure $Z$ there and retain the classical result for the eventual leaf call, ignoring its setting. This latter branch wins $3/4$, since one hub setting guarantees agreement and the other gives a fair result. Unused endpoints are ignored. The two stars use disjoint local time labels and independent pairs. Thus exactly two links suffice to saturate the bound for every $m$. An equivalent implementation queries a hub only when called, and the earliest leaf in the absence of a hub call. Advance knowledge of the future local call is unnecessary.

**One intervention.** Take a uniform integer $u$ in $[0,2m)$. Map the first $m$ entries to label 0 and the others to their respective leaves. Feed Nova $u$ through that map. For Sol, switch between the same map and the same map after adding $m$ modulo $2m$. Each listed optimum allows a strategy configured for that world. A single strategy unaware of a per-trial randomized switch cannot attain both optima. Saturating the diagonal would spend every row’s bonus, leaving none for the crossed edges. The switch acts inside the referee. The raw integer never reaches either station. The resulting single change of pairing preserves every local clock frequency.

At $m=4$ and a stored pair retaining 80% of its spin correlation, the stored strategy scores 78.28427%. It loses against a perfect fresh supply in the aligned game, and beats the **exact** fresh limit of 77.58883% in the crossed one. This survives whenever the stored contrast exceeds $(1+(\sqrt2-1)/m)/\sqrt2$. The game lets the player cross the eight links manually. The automated test covers 1,680 arrangements distinguished by the order of Sol's labels, including 24 winning arrangements. A fresh game's index is sampled with replacement after programming, independently of both devices. The puzzle presents expected scores.

## 4. Optimize a lab schedule

Fix nonnegative marginal masses $a,b$ with equal total $T$. Let $s_{ij}$ be the planned stored score minus $3/4$, divided by $d$, or a conservative lower bound on that number. The planner may forbid combinations, such as ones where a message could arrive. Every allowed entry must refer to a **single consistent pair of local controllers**. Giving the optimizer a different optimal angle for Nova depending on Sol's unknown deadline would invalidate the physical interpretation.

The designer chooses nonnegative masses $p_{ij}$ with those row and column sums. Use nonnegative covers $u_i,v_j$. On every allowed cell impose $p_{ij}\le u_i+v_j$. The designer maximizes

$$ \sum_{ij}s_{ij}p_{ij}-\sum_i u_i-\sum_j v_j . $$

Divide by $T$ and multiply by $d$ to get a certified difference in success probability. This maximizes the margin against the matching bound. It need not find the actual worst case for a physical team with unknown achievable correlations. Even a negative optimum leaves other choices of measurement policy or tighter physical bounds open.

The dual is a direct check. Supply vectors $f,g$ of unrestricted prices and nonnegative $z$ with row and column sums at most one. Require $f_i+g_j+z_{ij}\ge s_{ij}$ on allowed cells. The objective above cannot exceed $a\cdot f+b\cdot g$. Multiply that last constraint by $p$ and substitute the cover to see this. Matching objective values prove global optimality of the chosen schedule **for the stated bound**. Forbidden cells have zero mass and can have zero $z$.

[The implementation](../blackout/clock_design.py) uses two-phase simplex and rational arithmetic with a finite pivot budget. It handles up to 12 labels per side. [The checker](../verify_design.py) reconstructs both objectives independently. Input requires integer histograms and rational bonuses as strings or integers. A null entry is forbidden. For an arbitrary score table this is a mathematical scheduling problem. Check physical feasibility of all input values and the no-communication horizon separately.

### A closed form for the ideal case

If each clock has $k$ labels and $s=1$ throughout, the minimum possible $M$ is at least $1/k$, because that is the average weight of a uniformly random permutation. For normalized histograms $r,c$ with $r_i+c_j\ge1/k$ for every pair, the unique minimizer is

$$ P_{ij}=(r_i+c_j)/k-1/k^2 . $$

It is nonnegative, has the required marginals and gives every permutation the same weight. Conversely equality forces every permutation to have the same weight. Swapping any two assigned columns in a permutation gives the four-cell additive identity. Summing that identity over the other row and column recovers the displayed formula. The family above satisfies the hypothesis for $k=m+1$. The optimal coupling has full support. For four leaves an integer realization uses 200 equiprobable threads. The hub–hub cell gets 32, each hub–leaf 17, each leaf–leaf 2. Each matching has 40. The puzzle's solution with eight threads has a weaker bound but admits a proof of attainability by fresh physical systems.

### Reproduction

~~~sh
python3 -m blackout stars --leaves 4 --visibility 4/5 -o experiment.json
python3 verify_design.py experiment.json
python3 -m blackout design examples/corridor.json -o corridor.json
python3 verify_design.py corridor.json
python3 verify_design.py
~~~

In the generated families, per-beat contrast survival is $r$ and initial visibility is $v$. For the specified fixed axes the normalized bonus is $1-(2+\sqrt2)(1-vr^{i+j})$. The code replaces the square root in the loss term by an upper approximation, then floors the conservative result to trillionths. Very small positive gains can therefore vanish or change sign in that rounded lower bound. The eight-label stress at $r=0.98$ retains a 6.3657-point certified margin. At $r=0.90$ the best value under this relaxation and these axes is negative. The [restricted corridor](../examples/corridor.json) is an abstract five-by-five scheduling test with forbidden cells. Its optimal margin is $63/160$ of one bonus. A further 24 seeded cases test the optimizer and checker. These are **design** comparisons. An apparatus must freeze the selected distribution, independently sample every trial and charge all missing detections. No result here measures an actual storage lifetime.

See the [experiment design file](../results/clock-designs.json), the [one-sided calibration protocol](protocol.md) and [related research](research.md).
