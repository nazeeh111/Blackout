# Can this archive settle the next update?

A researcher has two circuits acting on copies of the same unknown state. Each circuit ends in a measurement. The expensive operation is obtaining another copy. The question is whether a proposed replacement lowers a specified loss.

Blackout works on the **difference**. A term the two circuits share disappears even if nobody ever measured it. For the remaining terms, the state must still be physical. If the archive contains near-perfect ZZ agreement and YY disagreement, XX cannot vary arbitrarily. Indeed the three observables commute and their product is minus the identity. The following implication holds without assuming a Bell state or a noiseless preparation.

$$
 \langle XX\rangle\ \ge\ \langle ZZ\rangle-\langle YY\rangle-1.
$$

The general engine can use much more than such pairwise implications. It searches for a weighted sum of old measurements and, optionally, one **new score** to calculate on every bit string from a requested basis. It chooses that score before the return. A second optimization asks how far apart two compatible source states could still be in their predictions. This gives a check on the cost of using a suboptimal measurement.

[Run the example](../examples/offline.py) · [Check a saved result](verification.md) · [Other observation models](inference.md)

## Scope and data contract

- One log is for one source, preparation, wiring, convention and validity window. Changing the loss, local circuit or final observable is allowed. Changing what generated the source invalidates reuse unless the declared errors cover that change.
- At each attempt the operator and basis are chosen before the outcome. For any matched Pauli product the conditional sign mean, before erasures, must be within the declared additive error of the same physical expectation. This covers bounded predictable drift. It does not grant robustness to an unknown jump, unbounded readout asymmetry, leakage, postselection, fabricated provenance or a change of preparation. A fixed, enlarged error allowance is part of the contract, never fitted by minimizing an interval.
- In a fresh batch, assume each conditional outcome distribution in the proposed basis is within the declared total variation distance of its ideal distribution. This implies a parity error at most twice that distance. A bound on a few individual parity errors need not imply such a distributional bound. Calibrating these quantities costs shots. Count those separately and include calibration failure in the overall error budget.
- The plan assumes a fixed number of scheduled attempts in each score batch, conditional on the transcript when requested. Report a missing outcome as lost. Use the full failure count even if a job produced nothing. The reported prospective width assumes a complete return. A partial return can be less informative.
- A transcript can support later questions chosen after reading the results. Fix the confidence level and retain the whole acquisition history. Do not restart the error budget on the same data, discard inconvenient batches or reset after looking at a confidence endpoint. Simultaneous claims across independent logs require an explicit overall budget too.
- Local angles and gate actions used by the compiler are ideal. Measured changes describe their action on the source. Include a separate approximation allowance if deploying imperfect gates. If a device only supplies nominal control labels, use the [finite-menu model](inference.md) to avoid interpolating between them.

The following results are mathematical consequences of these assumptions. They are not a device certification or a claim of priority.

## 1. Compile an observable instead of a circuit transcript

For a linear loss with measured Hamiltonian $H$, old circuit $U$ and proposed circuit $V$, form

$$
 D=U^\dagger H U - V^\dagger H V
   = bI+\sum_j h_jP_j .
$$

Positive expectation means the change helps. The compiler propagates local Pauli products backward through the relevant gates, collects identical terms and differentiates products of trigonometric factors. [The path compiler](../src/blackout/propagation.py) also supports a fixed product input and unknown output targets. In a half-squared loss the unknown target-square term cancels, leaving an affine contrast on those targets. Every truncated branch contributes its worst-case magnitude to a separate additive error, denoted $\epsilon$. The compact dual optimizer uses the exact expansion. Large expansions fail explicitly at the path cap.

The engine works in a chosen operator algebra. The default starts with the query and searches for relevant recorded directions on its support. For terms of weight up to two it considers all local Pauli axes. On longer strings it tries uniform axes. Supply explicit anchors, for example a high weight stabilizer, to retain another observable. An empty anchor list disables automatic expansion. Adding a direction makes its algebra available. It does not assert its expectation. All guarantees about optimality are relative to the **retained constraints**.

## 2. Work in the algebra the comparison actually needs

Encode each Pauli product by two binary masks, discarding its phase for the purpose of identifying independent labels. Close the labels under XOR. With $r$ independent labels there are $2^r-1$ nonidentity products. Restore phases using $Y=iXZ$. Multiplication order matters. The coordinates $z_j$ are the real expectations of these products.

A vector $z$ is realizable if and only if

$$
 I+\sum_j z_j P_j \succeq 0.
$$

To see necessity, average any realizing state over all Pauli conjugations commuting with the retained generators. Under binary symplectic orthogonality, taking the orthogonal complement twice recovers the generated span. Every other coefficient vanishes in the average. Sufficiency follows by dividing the displayed matrix by the physical Hilbert space dimension. This is an exact projection onto a subalgebra. It imposes no purity, low-rank or stabilizer-state promise.

[The implementation](../src/blackout/_algebra.py) uses symplectic elimination. Each of $p$ anticommuting pairs becomes one logical X/Z pair. The remaining $r-2p$ central signs label sectors. All sign assignments occur by Pauli orthogonality. The direct sum has $2^{r-2p}$ blocks of side $2^p$, a total of $2^r$ matrix entries per operator. Normalized traces and extreme eigenvalues agree with the physical representation. Storage for the complete transform scales as $4^r$. The default cap per dense block is eight generators and the hard cap is ten. This can be useful on very long Pauli strings. It remains exponential in the number of independent labels. For larger queries, [factorization and spin representations](scaling.md) can give exact reductions when the structure permits. The solver refuses unsupported closures.

## 3. Validity when researchers keep changing the question

### Archive intervals

At weight $k$ on $N$ wires there are $\binom Nk3^k$ possible words. A word has a predictable sequence of matched attempts. Spend one quarter of the lab error probability $\alpha$ on historical word intervals and one quarter on pooled word intervals with the larger, fixed error allowance. Within either collection allocate

$$
 \delta_k=\frac{\alpha}{4k(k+1)\binom Nk3^k}
$$

to each word. The sum is bounded by the assigned budget. Arbitrary settings and arbitrary outcome-dependent timing are allowed under the contract above. There is no independence assumption between different products evaluated on the same shot.

For a fair comparison to a fixed Bernoulli law of mean $p$, integrate the likelihood ratio against the Jeffreys beta prior. The resulting nonnegative martingale starts at one. For $n$ attempts the integrated likelihood is at least the best Bernoulli likelihood divided by $2\sqrt n$. One proof writes its ratio to the best likelihood as a function of the number $j$ of successes. Consecutive ratios differ by the factor $f(j)/f(n-j-1)$ with

$$
 f(x)=(x+1/2)x^x/(x+1)^{x+1}.
$$

Use the continuous value at zero. The derivative of $\log f$ is $1/(x+1/2)-\log(1+1/x)<0$ for positive $x$. The minimum likelihood ratio is therefore at an endpoint, where it equals $\binom{2n}n/4^n\ge1/(2\sqrt n)$ by induction. Ville's inequality gives the following conservative two-tail test, simultaneously in $n$.

$$
 n\,\mathrm{kl}(\widehat p,p)\ \le\ \log(4\sqrt n/\delta_k).
$$

Here $\mathrm{kl}$ is the binary relative entropy. For a one-sided conditional mean bound, couple each matched trial by a fresh uniform variate to a Bernoulli trial at the limiting probability. The crossing event for that tail is monotone in the running success count. The corresponding independent sequence dominates even with predictable choices of which shots match. For the opposite tail use the reverse domination. Count erasures as failures for the lower test and as successes for the upper test. Map probabilities back to signs by $2p-1$ and widen by the predeclared sign error. Keep old constraints, including earlier prefixes. This is why stopping or making a new query does not cost a fresh archive-wide confidence budget.

### Scores committed before acquisition

The following describes a standard fixed batch. With an [archive lock](replay.md), the fresh-score allowance is halved to pay for the original validation block. [Interruptible batches](stream.md), [conditional bounds](envelope.md), [fixed tests](power.md), [joint readouts](joint.md) and [balanced blocks](strata.md) spend the payment using their own rules. Replaying or displaying a certificate does not spend another payment.

At acquisition $j$, spend $\delta=\alpha/(2j(j+1))$ on the **one** fixed statistic selected by the planner. Normalize its range to $[0,1]$. Conditional on the preceding transcript, the Bernoulli Chernoff exponent is valid for this bounded variable by convexity of the exponential and iteration of conditional expectations. Use $\log(2/\delta)$ for each tail. Again use opposite erasure completions and widen by the total variation error $\eta$ on the normalized scale. No assumption of independence between parity columns is needed.

Write $\operatorname{osc}(s)=\max s-\min s$ for the span of a score over outcomes. Pinsker's inequality bounds the width of this interval in the original units by $\kappa\operatorname{osc}(s)$ where

$$
 \kappa=\min\{1,\sqrt{2\log(2/\delta)/n}+2\eta\}.
$$

This is a worst-case forecast for a complete return. For $L$ lost attempts add $L/n$ inside the minimum. The actual returned interval uses the tighter binary divergence inversion. Store the whole score constraint. Keep the raw data too, so the same outcomes can support other words under the simultaneous budget. If only an aggregate parity was returned, no single-site counts are invented.

Together the two archive collections and the sequence of scores have failure probability at most $\alpha$, conditional on the external error contract. These are time-uniform **coverage** statements. They cannot force a conclusive update.

## 4. A certificate for a learned circuit

Write the retained information as $l\le Az\le u$, and denote the resulting compact set of physical moments by $K$. Let $m=(u+l)/2$, $d=(u-l)/2$, $O(v)=\sum v_jP_j$. For any real multipliers $w$ define

$$
 F(v,w)=\lambda_{\max}(O(v-A^T w))+m^Tw+d^T|w|.
$$

Then $v^Tz\le F(v,w)$ throughout $K$. Indeed the residual is bounded above by its largest eigenvalue and each signed row by the appropriate interval endpoint. Taking the infimum over $w$ is exact for nonempty $K$. To see this, enforce the interval constraints with the support function of the box. Interchange the infimum over the multipliers and the supremum over the compact convex state space by the convex minimax theorem. Infima need not be attained at finite multipliers. For any trial multipliers the bound remains valid. A lower bound is obtained by negating $v$ and the result. Add the known offset, then widen both endpoints by $\epsilon$.

[The trainer](../src/blackout/training.py) jointly optimizes angles and the multipliers of the upper bound on **new minus old** loss. Replacing the largest eigenvalue by $\tau\log\operatorname{Tr}\exp(O/\tau)$ gives a smooth upper bound, within $\tau\log D$ of the original for representation dimension $D$. Its derivative is a Gibbs expectation. A smoothed absolute value also dominates its nonsmooth counterpart. Local derivatives are analytic, including tied parameters and angles where a sine vanishes. A feasible source completion may initialize the proposal. The final decision rechecks the nonsmoothed bound. A nonconvex training run can miss a better circuit.

For a proposed update the lab requires a feasible center in the retained model before approval. A negative bound on the width is evidence of an inconsistent archive. A center search that fails without such evidence is reported as unchecked. Neither case approves an update. This is a local consistency test. Incompatibilities outside the retained algebra may escape detection.

## 5. What should the instrument measure next?

Consider one product Pauli basis. Let $p_z$ be the probability vector of its visible parity subgroup, that is, all retained terms readable in this basis. The subgroup has independent sign generators. Its character matrix $M$ maps parity coefficients $q$ to centered scores $Mq$ on all joint sign outcomes. These span every centered function of the reported signs. Qubit-wise compatibility ensures no unknown phase. The following equations embed $q$ into the full vector of coefficients, with zero on invisible terms.

Use one **common** score in two different one-sided inequalities. For all $z\in K$,

$$
 -F(-h+q,w_-) \le h^Tz-q^Tz \le F(h-q,w_+).
$$

A return bounds $q^Tz$. Its center cancels from the width. Before observing any shot we can minimize the worst-case width certificate

$$
 W=\inf_{w_+,w_-,q}
 F(h-q,w_+)+F(-h+q,w_-)+\kappa\operatorname{osc}(Mq).
$$

There is a matching lower problem for **this width criterion**.

$$
 W=\max_{\substack{z_+,z_-\in K\\
 \mathrm{TV}(p_{z_+},p_{z_-})\le\kappa}}
 h^T(z_+-z_-).
$$

**Derivation.** Eliminate the two multipliers by the support result above. Write the resulting two maxima over a pair of states, and interchange maximum and infimum again. For their distribution difference $v=p_+-p_-$, the remaining infimum over centered scores $s$ is that of $\kappa\operatorname{osc}(s)-v^Ts$. As $v$ sums to zero, centering does not change either term. The supremum of $v^Ts$ over scores of span at most one is total variation, attained by the indicator of the positive entries up to a constant. The infimum is zero when the constraint holds and negative infinity otherwise by scaling. This proves the formula, including the case of an incomplete measurement basis.

Thus a feasible pair gives a lower witness for a setting. Minimize the upper bounds across all available settings. Taking the minimum of the lower witnesses across the same set of settings gives an independent floor, if one was recovered for every setting. A richer visible subgroup can always ignore extra bits, so dominated settings can be dropped. A full physical readout outside the retained algebra cannot improve the worst-case lower example merely by exposing unretained parities. The twirled realizing states have zero expectation outside the algebra, hence distribute uniformly among results with the same visible signs.

The forecast adds $2\epsilon$ to both sides for the declared symmetric approximation interval. The optimization gap is the distance between explicit witnesses. It concerns the chosen width criterion at a **fixed batch size**, with common noise and cost per basis. It is neither a sample lower bound over every statistical procedure nor a proof that a proposed measurement maximizes the probability of acceptance. A better joint test, a different confidence sequence or a protocol measuring several bases may be cheaper. For a different fixed-variance problem with a minimum shot count, see [planar design](design.md).

### Numerical implementation

[The solver](../src/blackout/_region.py) alternates a projection onto physical moments with updates of the interval multipliers and score. Projection onto physical moments is an eigenvalue simplex projection because the retained algebra is complete and the basis is orthonormal in normalized trace. The proximal step for score span clips equal amounts from the two tails of its outcome vector, giving a constant when the thresholds overlap. Every finite multiplier iterate gives an outer witness. A candidate pair is contracted toward a common verified center to obtain an inner witness when possible. Small gaps are numerical results, never a convergence assumption. The checker uses a different representation and enumerates visible subgroups via maximal cliques.

## 6. From precision to a batch size

Specify a desired total interval width. A feasible witness at $n$ attempts also gives a line as a function of $\kappa$ because its weights and score are fixed. For smaller batches, increase the score price until the line reaches the target. The same inner states remain feasible because the smaller batch relaxes the total variation constraint. At the next candidate size the solver can try a different score or produce a better lower witness. The budget search stores both a feasible forecast and the largest proven exclusion it found. A strict exclusion at $n-1$ rules out every smaller integer batch by monotonicity.

The implementation can legitimately return a feasible batch with a gap, an insufficient budget, or an undetermined result. Numerical error guards are added to prospective widths. A positive minimum claim refers to the analytical width envelope and the common menu, calibration price and reliability contract. The verifier independently checks the spectral and state inequalities with numerical tolerances. It is not a formal exact-arithmetic proof. A single permitted batch at the threshold is the unit of work. Stopping before the cap invalidates a fixed-size score test. For sequential collection, request `anytime=True` before training and follow the separate prefix rule.

## Context

Relevant prior work includes [time-uniform confidence sequences](https://arxiv.org/abs/1810.08240), [adaptive shadow prediction](https://arxiv.org/abs/2410.15501), [minimax estimation of fidelity](https://arxiv.org/abs/2112.07925), [constraint-enhanced learning](https://arxiv.org/abs/2609.39935) and [Pauli setting coverage and covariance](https://arxiv.org/abs/2611.23827). The combination investigated here is a dual certificate used both for optimization and to precommit one score on the next setting, with a checkable pair of compatible alternatives for each possible basis. A complete literature priority assessment and prospective hardware validation remain open.
