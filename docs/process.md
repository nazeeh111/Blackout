# Learn a channel you can run

Suppose you can prepare a qubit along three axes, send it through a device and measure its output. Can you replace the device by a small gate sequence, with numbers behind the approximation? Blackout fits a **mixture of one to four circuits**. For each fresh input draw one branch using its saved probability and run its three rotations. Do not average amplitudes, run the branches in series, or read the input first.

The output has two distinct checks. One measures how close the optimizer came to the best training solution under the chosen branch limit. The other measures whether the fitted model predicts a specified set of outputs better than a rival. A near-zero training gap can accompany inconclusive validation.

## Start with six preparations

`X0` means the positive eigenstate of X. `X1` means its negative eigenstate. Likewise for Y and Z. For each input collect three **separate** histograms keyed by output measurement axis. Bit `"0"` means the positive sign and `"1"` the negative sign in that basis. Report missing attempts as `"lost"`. No timestamps, artificial shot pairings or state vectors are required.

~~~python
from blackout import ProcessLog

# Example for one input. Use the same shape for the others.
x0 = {"X": {"0": 945, "1": 55},
      "Y": {"0": 516, "1": 482, "lost": 2},
      "Z": {"0": 501, "1": 499}}

# positives contains X0, Y0, Z0. negatives contains X1, Y1, Z1.
pilot = ProcessLog.from_counts(positives, source="link-A", predictive=True)
candidate = pilot.fit(rank=2)
competitor = pilot.fit(family="pauli", robust=False)

# Later, attach the other three input preparations without refitting.
log = pilot.with_counts(negatives, source="link-A")
trial = candidate.evaluate(("X1", "Y1", "Z1"), log=log, reference=competitor)
print(trial.empirical, trial.lower, trial.upper, trial.status)
print(log.verify(trial))
~~~

Use `predictive=True` only under the validation conditions below. The default uses simultaneous coordinate intervals alone. With existing one-qubit settings and outcomes, `ProcessLog.from_logs({"X0": data_x, ...}, source=...)` accepts a distinct fixed `Shadows` or `ParityLog` for each preparation. It sums calibration, checks for repeated job IDs and uses the largest declared bias. Keep the mapping to the actual apparatus and preparation yourself. The loader cannot verify source identity. Use fixed sizes, complete XYZ settings, an exogenous measurement schedule and nonoverlapping jobs. Never use an adaptive stopping time as a fixed sample size.

Choose `robust=False` to minimize training squared error. The default optimizes a lower bound on improvement over identity. `family="isotropic"` fits uniform contraction, `"pauli"` fits three diagonal entries, and `"axial"` includes a phase rotation about Z. `"unital"` permits a hard `rank=1,2,3,4` branch limit. In every case the returned map takes the completely mixed state to itself. This model class cannot reproduce a general relaxation channel.

Run a fully local holdout example and verify its export with

~~~sh
python examples/process_fit.py --out channel-lab
blackout verify channel-lab/train.json channel-lab/validation.json channel-lab/replacement
python -ISB src/blackout/audit.py channel-lab/validation.json
~~~

`trial.save(path)` keeps the model, counts, roles, numerical comparator and witnesses, including for an unresolved comparison. `ChannelDecision.load(path, log=log)` rechecks them, and `trial.export(path)` requires a strictly positive lower bound. `verify_deployment(path, lab=log)` checks the probabilities and all QASM files against the measured archive. `trial.fit.sample(rng).qiskit()` returns a runnable branch. `trial.fit.circuit(j).pennylane()` queues branch `j` in a QNode. `trial.fit.predict(v)` returns the mean output Bloch vector. The controller needs classical randomness. The comparison concerns predictions of an ideal compilation. Noise in running the replacement itself needs a separate allowance or experiment.

## Two IBM hardware replays

Each [record](data.md#single-qubit-output-tomography) has **9,216 attempts on positive preparations for fitting and 9,216 on the opposite signs for evaluation**. One fixed source per device. We examined the public aggregates in advance. The split is retrospective. The predictive refinement and comparisons with the unconstrained learner came after the first fit. All 14 models on each job share the same data and all attempts are counted once. No settings were submitted to IBM.

Mean squared error over nine held-out sign averages, lower is better. A tick means a positive lower gain over identity under the stated model at a per-job error budget of 5%. It does not denote an independently replicated hardware result.

| Prediction rule | Kingston | Phoenix |
|---|---:|---:|
| Identity | 0.004061 | 0.006951 |
| Classical linear least squares | 0.000544 | 0.003414 |
| Empirical isotropic | 0.001667 ✓ | 0.002560 ✓ |
| Empirical diagonal | 0.001550 ✓ | 0.002785 ✓ |
| Empirical axial | 0.000551 ✓ | 0.001769 |
| One rotation sequence, empirical | 0.002947 | 0.006025 |
| Two branches, robust | 0.002596 ✓ | 0.004358 ✓ |
| Three branches, empirical | 0.000555 ✓ | 0.003509 |
| Four branches, empirical | 0.000544 ✓ | 0.003414 |

The unrestricted training predictor happened to be physically realizable on both jobs. The four-branch fit reproduced its predictions. **No fit established a gain over classical linear prediction.** On Phoenix the axial model has the smallest recorded error. Its interval against identity still crosses zero. An estimate of the sampling contribution alone is 0.000704 on Kingston and 0.000721 on Phoenix. The [complete table](../results/process.json) preserves the signed result after subtracting this term. This correction uses independent identically distributed validation signs per cell and a fixed predictor independent of that block. Picking a model based on the table can bias the corrected risk.

The predictive constraint added three positive decisions on Kingston and none on Phoenix relative to the coordinate part of the same inference budget. The Kingston empirical four-branch gain interval changed from [−0.002663, 0.010477] to [0.000532, 0.006643]. On Phoenix the same rule gave [−0.003813, 0.011346]. The trained model transfers imperfectly. The confidence calculation permits precisely this failure. The largest checked numerical training gap was below $2\times10^{-10}$ on these runs. There is no such promise on arbitrary inputs.

## What the optimization proves

Write $A_{ji}$ for the mean output along $j$ given a preparation along $i$, multiplied by the input sign. Average equally over the selected signs for each axis. Each axis receives equal weight even when the counts differ. For a candidate matrix $M$ compare $L(M,A)=\lVert M-A\rVert_F^2/9$ to the same loss for $R$. If both signs are present, averaging their individual squared losses adds a constant independent of the model. The **difference** still equals

$$G_R(M,A) = (\lVert R\rVert_F^2-\lVert M\rVert_F^2+2\langle M-R,A\rangle)/9.$$

The default rival is identity. Any bounded $3\times3$ numerical predictor is allowed, including a purely classical one. The report identifies the comparator matrix. It does not certify how that comparator was produced. Erased signs contribute zero to the displayed point estimate and count adversely at each interval endpoint.

For a unit quaternion $q=(w,x,y,z)$ use the unitary $wI-i(xX+yY+zZ)$. Its rotation is quadratic in $q$. Consequently the mean rotation is linear in $Q=E[qq^\top]$, a positive semidefinite real matrix of trace one. Every such $Q$ has an implementation with as many branches as its rank by spectral decomposition. For the rotation map $B$, direct expansion gives

$$\lVert B(Q)-B(T)\rVert_F^2 = 4\lVert Q-T\rVert_F^2$$

for symmetric trace-one matrices. Inverting the map on $A$ gives the trace-one matrix implemented by `_moments`. To minimize distance, align eigenvectors by the trace inequality. Keep the largest $r$ eigenvalues, then project them onto the probability simplex by subtracting a common threshold and clipping below zero. Sorting and the trace constraint justify the top-$r$ choice, including degeneracy. The smaller symmetry families first project onto their linear subspaces. Averaging by conjugation under all rotations, the Pauli half-turns or rotations around Z gives respectively the isotropic, diagonal or axial projections. The full convex feasible set is invariant and its nearest point is unique, so that nearest point retains the symmetry. These three fits have no extra rank constraint.

For robust training, let $\mathcal A$ be the coordinate box for the training response and $G=G_I$. The program searches for $M$ with a large $\min_{A\in\mathcal A}G(M,A)$. For **any** $Z\in\mathcal A$,

$$\max_M\min_{A\in\mathcal A}G(M,A) \le \max_M G(M,Z).$$

The right side is the projection just described. Projected subgradient steps search for a good $Z$. Each iterate supplies both a feasible model and an upper bound. The gap stays meaningful if the search stops early, even when the rank cap makes the feasible set nonconvex. The empirical fit uses a singleton instead of a box. The [standard-library verifier](../src/blackout/audit.py) rebuilds the output rotation using the serialized Euler angles, constructs the quadratic form by polarization and diagonalizes it separately by Jacobi rotations. Its checks are numerical. The gap refers to this training objective and model family only.

## A reusable likelihood constraint

The basic simultaneous box covers both endpoints of all 18 possible signed means, including ones unused by the current question. Invert the Bernoulli Chernoff bound on each endpoint with budget $\alpha/36$, subtracting or adding the declared conditional sign error `bias`. Treat each erased outcome as adverse. This requires a fixed latent mean per cell up to that conditional error, including given earlier outcomes. It excludes common latent errors that violate that bound. The intervals can be used for data-dependent changes of benchmark, branch limit or model.

The optional predictive mode spends half of $\alpha$ on that box. It reserves the other half for **all** contrasts on the three negative preparations. Before acquisition fix these roles, the count targets, the budget and the error assumption. The positive block must be available first, or independent of the validation block. Conditional on the entire positive block and prior validation outcomes, the signed probability in each validation cell must remain within $b/2$ of its fixed target $p_i$, where $b$ is the declared sign bias. The order of interleaved jobs in a public table alone does not prove this. Select the method before inspecting the validation block when claiming prospective coverage.

With positive-probe counts $(a_i,c_i,l_i)$ for plus, minus and lost, forecast $f_i=(a_i+l_i/2+1/2)/(a_i+c_i+l_i+1)$. On a **negative** probe count bit one as the signed success. Project $f_i$ onto $[p_i-b/2,p_i+b/2]\cap[0,1]$ to get $q_i$. The one-observation likelihood ratio for forecast $f_i$ against $q_i$ has conditional expectation at most one. Indeed, its expectation minus one is $(f_i-q_i)(p_{\mathrm{actual}}-q_i)/(q_i(1-q_i))\le0$, using the possible outcomes on boundary faces. Thus any preselected subset of cells has a joint likelihood ratio of expectation at most one by iteration. Average over including each cell with probability one half. With $k_i$ signed successes out of $n_i$, this yields the log of a single nonnegative statistic of expectation at most one,

$$H(q)=\sum_i\log\left[\frac12+\frac12(f_i/q_i)^{k_i}\left((1-f_i)/(1-q_i)\right)^{n_i-k_i}\right].$$

Each poor forecast can lower the log statistic by at most $\log 2$. By Markov's inequality $H(q)\le\log(2/\alpha)$ except with probability at most $\alpha/2$. The feasible region is convex by log-sum-exp. It is **one event for every rival and every later choice of coefficients**. A missing validation sign disables this refinement. A full block selected because it has zero losses still has to satisfy the unconditional error accounting. A contradiction between bounds prevents export.

To check a linear lower bound on $d\cdot q$, choose any interior point $z$ and multiplier $t\ge0$. Write $L=\log(2/\alpha)$ and $g=\nabla H(z)$. A tangent gives

$$d\cdot q\ge d\cdot z+t(H(z)-L)+\min_{u\in[0,1]^9}(d+tg)\cdot(u-z).$$

For gain the coefficient is $d=4(M-R)/9$ after flattening. Charge another $b\lVert d\rVert_1/2$ to transfer from $q$ to $p$. Repeat with $-d$ for the upper endpoint. The final minimum is a sum of scalar endpoint minima. A bad search can only weaken a verified bound. The stored points are independently checked using decimal arithmetic.

Related work includes [unital qubit channels](https://arxiv.org/abs/2301.01358), the [convex hull of rotations](https://arxiv.org/abs/1403.4914), [projected least squares for processes](https://arxiv.org/abs/2107.01060), [universal inference](https://arxiv.org/abs/1912.11436) and [confidence sequences for state tomography](https://arxiv.org/abs/2601.20761). Blackout combines branch-limited fitting with a checkable gap and reusable contrast bounds. These records do not establish literature priority, accurate prediction on arbitrary inputs or a speedup over classical computation.
