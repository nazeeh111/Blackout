# When is a controller safe to deploy?

Blackout separates two kinds of experiment. A *Pauli log* records the actual basis and outcomes on labeled wires. Use [Lab](lab.md) for those. A *control archive* records which pair of detector settings produced a parity or histogram. Use [Trainer](../src/blackout/session.py) for these. The two observations support different conclusions.

## The task

Each controller receives one input and reports one sign. A positive entry of the integer matrix $W$ rewards agreement. A negative one rewards disagreement. Its magnitude gives the frequency weight. For example, $W=((1,1),(1,-1))$ is the four-cell CHSH task. Write $M=\sum_{ij}|W_{ij}|$. A policy with product means $E_{ij}$ succeeds with probability

$$
 \frac12+\frac1{2M}\sum_{ij}W_{ij}E_{ij}.
$$

Controllers do not see the other's input, result or decision. They agree on a table and any shared randomness before the inputs arrive. An action is a constant or a local rotated spin with an optional sign flip. Multiply every spin output by the same independent fair sign on both sides. This leaves spin-spin correlations unchanged and makes a mixed constant-spin term zero even with biased marginals. An all-constant controller needs no source. No communication between the agents is required during deployment. Training and auditing can use both sets of records.

### Classical comparison

With the left table $a$ fixed, a best right sign in column $j$ is the sign of $\sum_i W_{ij}a_i$. The exact best classical probability is

$$
 \frac12+\frac1{2M}\max_{a_i=\pm1}\sum_j\left|\sum_i W_{ij}a_i\right|.
$$

Any shared-random strategy mixes deterministic pairs of tables. A mixture cannot exceed the best deterministic value. Blackout evaluates the maximum with integer arithmetic, exploiting the global sign flip and a Gray-code walk over the smaller side. The separate verifier enumerates the left actions in ordinary binary order. The implementation caps each side at twelve inputs.

The word **classical** in a result has a stronger meaning than failing to improve. It requires one of these sufficient tests.

- A classical policy achieves probability one.
- For a two-by-two logged menu every odd-minus sign facet of the full-correlation polytope is at most two after uncertainty. Together with the physical bounds of one on each entry, these are precisely the vertices' convex-hull inequalities. Equivalently one can enumerate the eight distinct rank-one sign matrices. This tests products with randomized marginals, without inferring a full conditional distribution.
- In the planar model, the upper bound on the tensor's nuclear norm is at most one. Its singular decomposition is then a mixture of rank-one contractions plus zero correlation. Each contraction is simulated by local randomized signs whose means are the projections of the requested axes on the corresponding singular directions.
- For balanced CHSH alone, an upper bound of one on the Frobenius norm is sufficient. The exact all-spin maximum is $1/2+\|T\|_F/4$. A mixed table with at least one constant cannot improve the classical value. For example, a single spin versus two spins has at most two useful cells, and a spin and a constant on both sides also have at most two.

The sufficiency proofs concern the stated task or control family. No test proves unentanglement. A **hold** can occur even when the source is useful.

## Observation models

The default published Fez and Torino control logs use a menu of two controls per side. Angles are detector labels. Reusing them and flipping their output signs is allowed. Estimating an intermediate direction would require an additional physical model. The menu optimizer enumerates six possible actions on each input of the smaller side, then takes exact best responses on the other side. At least one side must have at most six inputs for this exact optimizer.

In the planar model, a spin at angle $a$ measures $\cos(a)Z+\sin(a)X$. Let $T$ denote the two-by-two table of ideal product expectations on $(Z,X)$. Physicality implies $\|T\|_{\rm op}\le1$. Each product reading has conditional mean within a declared additive bias of $x_i^T t$, with $t=\operatorname{vec}T$ and $x_i=s_i\operatorname{vec}(a_i b_i^T)$. Here $s_i$ is the known sensitivity and the two local axes are unit vectors. The menu version uses scaled coordinate vectors instead. The acquisition setting and its count are fixed before its observations. A common target $t$ must work throughout. Changes in response, approximation, drift or calibration beyond the declared errors invalidate the interval.

Every proposed change of task or controller compiles to an offset and a four-vector $c$. The quantity of interest is the difference between two successes on that same task. The planner does not subtract two separately inflated confidence intervals. It first subtracts coefficients, so terms common to both predictions vanish.

## Simultaneous evidence

For one outcome only, let $k$ be the number of reported parity signs, one for product and two for a Bell analyser. Write $X$ for the matrix of its $k$ feature rows and $y$ for the vector of signs. Accumulate

$$
 G=\sum X^TX/k,\qquad b=\sum X^Ty/k .
$$

Both columns from a joint shot can be correlated. In any direction $u$, the half-range of $u^TX^T y/k$ is at most $\|Xu\|_1/k\le \|Xu\|_2/\sqrt{k}$. Hoeffding's lemma therefore gives a conditional moment generating function bounded by the design quadratic. The resulting exponential supermartingale for the centered score $S$ is

$$
 \exp(u^T S-u^T G u/2).
$$

Integrate over $u\sim N(0,I/\lambda)$ and apply Ville's inequality. Simultaneously at all observation times and in all directions, with probability at least $1-\alpha$ over the fixed grid of six ridges,

$$
 |u^TS|\le
 \sqrt{u^T(G+\lambda I)u\,
 [\log\det(I+G/\lambda)+2\log(6/\alpha)]}.
$$

This is the [self-normalized least-squares construction](https://arxiv.org/abs/1102.2670). The positive grid is fixed in [the implementation](../src/blackout/evidence.py). It costs one union bound over the ridges. Directions, comparisons and stopping times may depend on the evidence. Empirical covariance of the measured signs supplies a diagnostic standard error only.

Choose $u=G^+c$ in numerical precision. The estimate is the offset plus $u^Tb$. Include the following extra widths.

1. Sum $|Xu|$ times the per-sign bias allowance over scheduled trials, divided by $k$.
2. Count missing outcomes as zeros and add the worst possible lost signed sum with these same weights. Never condition on a response arriving.
3. Add the supplied error on the contrast and the unrepresented residual $c-Gu$ in nuclear norm, or one-norm on a finite menu.

A relative support test refuses a point estimate if the residual exceeds $10^{-9}\|c\|_2$. Missing directions are not treated as zero measurements. Repeated-setting conflicts and evidence for a planar singular value above one trigger a separate veto. That check is a diagnostic. It cannot prove stationarity or eliminate hidden communication on arbitrary hardware. A lab needs external records of timing, randomization, readout and source preparation to support those claims.

## Learning with incomplete coverage

For balanced CHSH, every unit-Frobenius two-by-two coefficient matrix $D$ is realizable by a pair of planar angle tables, up to the score factor $1/4$. Let $U$ contain the left singular vectors of $D$ and let $S$ be the sign table. Put the left axes in rows of $U^T$ and the right axes in rows of $S^T U^T D$. Each right row has squared length equal to the sum of squared singular values, one. The coefficient of the task is $U S S^T U^T D/8 = D/4$. Conversely a spin policy gives a unit-Frobenius coefficient after rescaling because the sum and difference of the right axes are orthogonal. This also proves the stated all-spin optimum.

In the supported subspace each ridge gives an ellipsoid around the projected least-squares estimate, enlarged by a sum of symmetric segments for bias and erasure. The best guaranteed directional score with a zero-gain classical fallback is obtained from the point nearest the origin in that set. For a nearest point $v\ne0$, the projection inequality makes $v/\|v\|$ a supporting direction. Any feasible point gives an upper bound on the guarantee by Cauchy–Schwarz. The [optimizer](../src/blackout/robust.py) reports the resulting gap for the best of the individual ridge bounds. A single ellipsoid can contain tensors that are not physical, so this is conservative. The [Pauli model](lab.md) enforces additional quantum constraints when applicable.

For general planar tasks, multiple alternating best responses include spin-only and mixed starts. Pairwise seeds preserve a strong classical subtask while allowing a subset of inputs to use measurements. The result is a proposal. There is no global optimality claim for arbitrary weights. Its measured contrast still needs to clear the uncertainty test.

## A faster family of related tasks

For $W=((p,p),(q,-q))$ with positive weights, a right pair of axes has sum and difference along perpendicular directions with lengths $2\cos t,2\sin t$. Optimize the two left responses, then $t$. For singular values $\sigma_1\ge\sigma_2$ the best all-spin probability is

$$
 \frac12+\frac{\sqrt{\max(p,q)^2\sigma_1^2+\min(p,q)^2\sigma_2^2}}{2(p+q)}.
$$

The larger weight gets the principal direction because the squared responses in perpendicular directions sum to the fixed squared Frobenius norm. Compare this answer with the exact classical maximum. The same mixed-table argument applies, with at most $2\max(p,q)$ useful signed weight.

A cheaper simultaneous bound is available for a restricted randomized class. Rotate both local frames together by $90^\circ$ on one value of a fresh shared bit. The effective tensor is the average of $T$ and its conjugate by a planar quarter turn. It has entries $((c,-s),(s,c))$ where $c=(ZZ+XX)/2$ and $s=(XZ-ZX)/2$. On a fixed balanced schedule pool ZZ with XX and XZ with sign-flipped ZX. Equal counts and common sensitivity are required within each pair. One-sided Bernoulli Chernoff inversion applies to each pooled mean even for unequal cell probabilities, by concavity of the log moment generating function. Allocate the error uniformly to both coordinates, both tails and all predeclared looks. Include erasures, known attenuation and bias. The rectangle's nearest point to the origin gives the optimal robust direction in this randomized family. This can sacrifice useful asymmetry.

Use FrameFamily for a fixed schedule. Portfolio splits the error budget equally between that family and a full planar estimate and takes the stronger certified result. Both histories must come from the same predeclared analysis schedule. Use Trainer for adaptive settings. The [comparison report](results.md) includes failures of the shortcut on unequal axes.
