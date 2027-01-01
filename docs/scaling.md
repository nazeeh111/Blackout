# Many wires, one physical shot

A 128-site magnetization measurement gives 128 bits on one copy. If every spin flips together, those 128 readings tell you as much about the mean as one sign. Blackout uses the **whole** score on each shot and never assumes that neighboring devices or distant bits fluctuate independently.

~~~python
from blackout import Lab
from blackout.verify import check

n = 128
lab = Lab.empty(n, source="chain", budget=2048, batch=2048)
energy = {f"Z{i} Z{i+1}": 1/(n-1) for i in range(n-1)}
question = lab.compare(energy)
plan = lab.minimum(question, width=0.35)
print(question.rank, plan.shots, check(plan.dump()))
~~~

The 127 neighboring parities share wires. They can still take any combination of signs. At the default confidence level, 332 complete shots suffice for the [common-score criterion](lab.md#6-from-precision-to-a-batch-size). The certificate includes evidence ruling out 331 for that criterion. A chain with a closing edge has a parity relation across the entire loop. Blackout can refuse that larger problem.

## What gets split

For a small query, the [full Pauli algebra](lab.md#2-work-in-the-algebra-the-comparison-actually-needs) retains every product and all compatible data. The default rank cap is eight independent binary labels per dense algebra. Lowering `max_rank` can reduce compute and also discard useful cross terms. When the joint closure would exceed this cap, the [factor builder](../src/blackout/_register.py) tries the following reductions.

1. Separate disconnected supports after canceling equal terms.
2. Within oversized groups, keep each binary dependence together. In binary Gaussian elimination, a dependent word and the generators representing it form a relation. Merge their groups. Also merge all words touching a wire on which incompatible axes occur. Distinct groups now have independent binary spans, and any axis they share is compatible across groups. For example, many terms `X0 Xi` and `X0 Zi` can share a reference.
3. For an oversized remaining group, try separating on axis conflicts alone. A group of pairwise anticommuting strings needs only a Euclidean ball of moments. Other groups still have to fit a complete small algebra. Require that one can remove groups successively such that **each nonidentity retained word in the removed group** uses a wire private to that group among those left. A different private wire can witness each word.

The third rule can represent `Z0 Xi`, `Z0 Yi`, `Z0 Zi` for every sensor $i$. Taking all three products on one sensor would introduce the same central label `Z0` on every sensor. Keeping only their three moments removes this artificial dependence. The algorithm deliberately fails if it cannot justify a reduction. It does not solve the general quantum marginal problem.

## Why arbitrary entanglement is allowed

For each group $b$, let $P_{bj}$ denote its retained nonidentity Pauli words, $z_{bj}$ their expectations and

$$D_b(z)=I+\sum_j z_{bj}P_{bj}.$$

For a full algebra $D_b$ must be positive semidefinite by Pauli twirling. For a group of mutually anticommuting strings the square of $\sum h_jP_{bj}$ equals $\|h\|_2^2 I$. The expectation vector must have norm at most one by testing the direction $h=z_b$. Conversely this norm bound implies $D_b\succeq0$. This is the spin-factor case. Its support function is the Euclidean norm and projection is radial clipping. For differentiable training the smooth upper bound is $\tau\log(2\cosh(\|h\|_2/\tau))$.

Across groups the operators commute. A product of at most one retained word per group, with at least one nonidentity choice, cannot equal a multiple of the identity. For the second rule this follows from directness of the binary spans. For the third, consider the first nonidentity choice in the removal order. A private site prevents cancellation. The two arguments compose since the original groups have independent spans.

Any physical state therefore restricts to admissible group moments. Conversely, for any such collection the matrix

$$\rho=2^{-n}\prod_b D_b(z)$$

is positive and has trace one. To check a given expectation $P_{bj}$, expand the trace of $P_{bj}\prod_c D_c$. In a closed group the product of two distinct words is proportional to another nonidentity word. In a spin group two different words anticommute. Their product is anti-Hermitian, and the trace with commuting factors from the other groups vanishes by cyclicity and anticommutation. Only the matching term remains. This constructs one realizing state. It places no independence assumption on the physical state that generated the measurements.

As a consequence, the largest eigenvalue of an additive residual is the sum of its group maxima. Local maximizing moments have a simultaneous realization. A training gradient can also be evaluated group by group, then backpropagated through the same parameterized circuit, including shared angles. The smooth temperature is divided by the number of groups. An earlier whole-score constraint can couple multiple groups in the current optimization.

## What the forecast proves

For a given basis let $s_b$ be a function of the visible parity signs in group $b$. Blackout plans an **additive** score $s=\sum_b s_b$. Each group of visible signs forms a compatible subgroup, with at most one nonidentity sign for a spin factor. The same noncancellation argument gives independent binary spans across these visible subgroups. Every combination of their sign outcomes is possible on some bit string. Thus the score range, written $\operatorname{osc}$, satisfies

$$\operatorname{osc}(s)=\sum_b\operatorname{osc}(s_b).$$

Spend the confidence payment once on the scalar sum. Do not split the payment by wire or add uncertainties in quadrature. Observed cancellations can also support [early stopping](stream.md).

Write $K$ for the set of all retained moments satisfying the group conditions and archive inequalities. These include every earlier committed score whose terms lie in the current space. An earlier joint score stays joint. Individual matched words also remain available for new questions. Other unretained constraints may matter to a richer analysis.

For the additive score, the [width dual](lab.md#5-what-should-the-instrument-measure-next) has the following form for the coefficient vector $h$ and forecast price $\kappa$.

$$
 W=\max_{z_+,z_-\in K}h^T(z_+-z_-)
 \quad\text{subject to}\quad
 \operatorname{TV}(p_{b,+},p_{b,-})\le\kappa\quad\text{for every group }b .
$$

Here $p_{b,\pm}$ are the marginal distributions of the visible signs. Minimizing over a sum of scores with a sum of span penalties imposes one total variation constraint per group. This does **not** assert a bound on joint total variation. A nonlinear function of the entire bit string, a different statistical test, or a different set of retained moments can change the optimum.

### Avoiding an exponential menu

When all archive rows are local and all product settings are allowed, both the state constraints and choice of maximal settings separate. The optimum is the sum of the local optima. Store one pair of alternatives for each local choice. For 128 three-axis sites, 384 local pairs can cover $3^{128}$ combinations. This counts combinations represented, without executing them.

When earlier scores couple groups, a local solution still gives an upper witness after recomputing the residual against the actual constraints. The [planner](../src/blackout/_product.py) also considers a residual suggested by the previous interval multipliers and reoptimizes on the assembled settings. A lower certificate requires **every combination** of local rival pairs to obey every archive row. For each sign, sum the separate minima and maxima of that row over the local alternatives. Contract all pairs toward the same feasible center until these extremes fit. Sum the smallest directional gains in each group for the resulting floor. Coupling can leave a gap. The gap is reported and a failed search alone never proves impossibility.

An explicit device menu restricts **whole settings**. The planner never recombines their columns to create a setting the device lacks. It drops dominated visible profiles and checks all retained alternatives.

### Costs and verification

Runtime depends on the number and sizes of the groups, the number of distinct local problems, and the archive rows. Dense transforms are exponential within a dense group. The current constraint matrix can be quadratic in total retained coordinates, and certificate length grows with history. There is no claim of efficient training for every general-purpose quantum circuit.

Run `python -ISB src/blackout/audit.py proof.json` from a checkout. The checker constructs independent binary bases, rejects incompatible shared wires, tests actual anticommutation and checks that retained terms cannot cancel across groups. It verifies separate paid shifts for each spectral residual. A second implementation checks positivity using left multiplication or a squared norm in the spin case. Numerical tolerances remain relevant. See [verification](verification.md) for provenance limits.

Pairwise anticommuting Pauli sums and their use for measurement reduction have a substantial history, including [unitary partitioning](https://arxiv.org/abs/1907.09040) and [molecular Hamiltonian measurement](https://arxiv.org/abs/1908.11857). Here the spin representation serves an offline physical feasibility calculation. It requires no entangling change of basis at acquisition.
