# What would it take to establish this update?

A model proposes a new measurement circuit. It may have been selected after inspecting thousands of candidates. Freeze its improvement over the current circuit. Before touching a processor, ask how many **fresh copies** a test needs to control false approvals and to detect an improvement of practical interest.

~~~python
from blackout import Lab

lab = Lab.empty(1, source="sample", budget=2000, batch=2000)
q = lab.compare({"X0": 0.4, "Z0": 0.6})
price = lab.power(q, gain=0.20, miss=0.10)
print(price.status, price.shots, price.alpha)   # minimum 307 0.0125
print(lab.verify(price))
price.save("price.json")
~~~

Here a false approval means selecting a candidate whose true gain is at most zero. The test aims for at least 90% power when the gain is 0.20 or more. The gain is in the units of the observable. The two risks apply to this decision on the stated model. There is no accuracy requirement on the intervening range. The first test spends 1.25% of error probability from a 5% study. The [full ledger](lab.md) also protects other questions and future experiments.

| Fresh measurement conditions on that one qubit | Result |
|---|---|
| Any product Pauli setting, ideal | 307 shots suffice. Even adaptive choices with a hard cap of 306 cannot meet both risks. |
| Same menu, total variation error up to 0.02 | 853 shots. The increased price follows from two harder-to-distinguish possible detector laws. |
| Only Z | No number suffices for this uniform guarantee. The maximally mixed qubit and a qubit of X polarization 0.5 have identical Z distributions and gains 0 and 0.2. |
| Any Pauli setting, total variation error up to 0.05 | The noise model permits identical observed outcome laws under the two hypotheses. |

Run `python -ISB src/blackout/audit.py price.json` from the checkout to check the calculation without NumPy or the optimizer. The lower bounds concern a **fixed maximum number of copies**. Early termination can reduce the mean far below this maximum. They are specific to single-copy product Pauli readouts, with the menu in the certificate. An arbitrary analog rotation, a joint measurement, or an informative prior changes the problem.

## Use the instrument only when ready

`lab.power` has no side effects on the acquisition budget. `lab.start` commits a random allocation. Save it before submitting any job. Both the settings and the auxiliary random draw must be independent of the source and its outcomes. Never redraw an inconvenient allocation. Each nonempty term is a separate, labeled job. Two jobs can use the same basis. On a device charging additional overhead, count it per job.

~~~python
if price.affordable:
    trial = lab.start(price)
    lab.save("waiting.json")
    for job in trial.jobs:
        print(job.index, job.shots, job.token)
        print(job.qasm())
~~~

A callback accepts one `job` and returns `job.reply(counts, job=instrument_id, lost=erasures)`. The highest wire appears first in histogram keys. Run the supplied readout **after** preparing the same source. The callback must persist its mapping from tokens to external job IDs and return an existing receipt on retry. Alternatively collect the jobs yourself in the order of `trial.jobs` and pass the list to `trial.reply`.

~~~python
restored = Lab.load("waiting.json", lab.initial, expected=price)
trial = restored.pending
receipt = trial.collect(acquire, directory="jobs")
current = restored.resume(receipt)
restored.save("after.json")
print(restored.verify(price))       # includes the outcome of the fixed test
print(restored.verify(current))     # the full comparison used for deployment
~~~

There is no optional early look inside this test. The executable decision uses a randomized count threshold. The trainer also inverts that test into a one-sided confidence bound on the measured combination and retains every matched parity for other objectives. These additional constraints can support a different decision. In particular, inconsistent inputs or a numerical feasibility failure can prevent deployment even after the fixed test rejects its null. Check the final comparison. Reconcile the private archive and receipts before exporting. Arithmetic checks do not establish whether the source or randomization is authentic.

## Which guarantee applies?

- `minimum` includes both a test and a pair of physical sources that excludes every smaller cap. Calibration shots and timing are reported separately from this copy lower bound.
- `sufficient` includes an achievable test. The search for a tight lower bound may fail, especially when one setting exposes several terms or controls can exploit correlations.
- `blind` exhibits two possible sources with different required answers and indistinguishable observations. Inspect `price.witness["vary"]` for the changing Pauli moments. A new setting or a tighter error contract may be needed.
- `unpriced` makes no impossibility claim. The proposed residuals may be unsuitable, or the required test may exceed the implementation limit of one million shots. The search handles up to 1,024 terms in an already supported comparison.
- `lab.screen(q, gain=...)` can return a `screen` or `None`. It charges omitted terms at their most adverse physical signs on both sides. An approval remains safe. Its power applies only when this **smaller** gain meets the target. The default considers terms with only adverse outcomes and no erasures. `omit=...` explicitly chooses the list. Always keep a fallback if other alternatives matter.

A quoted price need not fit the lab. `affordable` checks the request cap and a worst-case calibration charge of one calibration per nonempty job. Actual costs follow the realized allocation. A shorter width-based design from `lab.minimum` answers a separate precision question.

## Derivation of the test

Write $z_j$ for ideal Pauli expectations on one fixed source. The true gain differs from $c+\sum h_j z_j$ by at most $e$. The gain margin is $m$. Fix a positive increment $g$ and the two hypotheses

$$
H_0:\ G\le m,\qquad H_1:\ G\ge m+g.
$$

The gain may be selected using the archive. Condition on the present history and on the source satisfying the **retained constraints**. They need not determine a unique state. The guarantee concerns fresh measurements. If a term is already accurately known, the planner can omit it and use the complete interval for its contribution. Let $[l,u]$ include the constant and all omitted terms, with coefficient signs respected. Let $H$ be the sum of absolute values of the remaining coefficients. An unsupported omitted term has its full range. The search ranks prefixes by observed interval width, considers the unpruned choice when available and prices up to four high-separation proposals. `reuse=False` requests the full objective. The candidate search is a heuristic.

For every copy independently draw a remaining word with probability $|h_j|/H$. Test whether its measured sign agrees with the coefficient sign. The ideal success probability is

$$
p=\frac{1}{2}\left(1+\frac{\sum_{\mathrm{active}} h_j z_j}{H}\right).
$$

The implementation samples the exact dyadic ratios of the stored weights. Under a total variation allowance $v$ per measurement, the null success probability is bounded above by $a$, and the alternative probability is bounded below by $b$, where

$$
a=\frac{1+(m+e-l)/H}{2}+v,\qquad
b=\frac{1+(m+g-e-u)/H}{2}-v.
$$

Use only $0\le a<b\le1$. A screen replaces the omitted contribution by its worst sign $-\sum_{\rm omitted}|h_j|$. On a screen, $H_1$ refers to the resulting lower surrogate. The null implication for the original gain is unchanged.

**Assumptions on grouped execution.** The full setting allocation is fixed before any feedback. Conditional on this schedule and the past, each recorded draw before loss must have the promised response law within the error allowance for that setting. This excludes changing the preparation in response to the assigned jobs. Given the allocation, couple each hit to an independent uniform variable to dominate the null by independent Bernoulli variables with the respective worst setting probabilities. Integrating over the multinomial allocation gives the ordinary binomial tail at the weighted mean of those probabilities, at most $a$. Reverse the coupling under $H_1$. This also handles conditional drift within the declared bounds. The probability statement averages over the random allocation. It need not hold conditional on the realized counts per setting. Erasures count as failures, preserving false-approval control. The advertised power assumes no erasures, unless their effect has already been included in the success-probability allowance for the complete observed process.

For hit count $S$ approve for $S>k$, or at equality with probability $r/2^{64}$. The ticket draws the integer coin uniformly from zero through $2^{64}-1$ before the experiment. Reject at equality when the coin is smaller than $r$. Require a positive hit. For fixed $n$ the verifier bounds

$$
P_a(S>k)+\frac{r}{2^{64}}P_a(S=k)\le\delta,\qquad
P_b(S>k)+\frac{r}{2^{64}}P_b(S=k)\ge 1-\beta .
$$

Here $\delta$ is the next score payment and $\beta$ is `miss`. To reuse the observation, invert the upper tail at the observed $S$, replacing $r$ by the realized coin plus one. This randomized upper-tail probability is super-uniform under the null. A lower probability bound $p_L$ gives the moment lower bound $H(2(p_L-v)-1)$ after clipping to the physical range. The same risk payment covers this inversion. All ordinary word bounds keep their own simultaneous allowance. The assignment and this one-sided bound count as one round, even if they require several jobs.

### Proving a smaller cap impossible

The library searches for two states of the form

$$\rho_\theta=2^{-n_{\rm wires}}\left(I+\sum_j z_j(\theta)P_j\right).$$

On a set of varying words give each coefficient the signed value $\operatorname{sign}(h_j)\theta$. Solve two scalar equations for the null and alternative boundaries, including the approximation allowance in the unfavorable direction. Every unspecified moment is zero. The checker verifies positivity by an absolute coefficient sum at most one or, for pairwise anticommuting support, squared norm at most one. It verifies every retained constraint using the stated coefficients as exact rationals. These states are witnesses for the displayed uncertainty set. Additional knowledge about the experiment, including constraints omitted from the comparison, can rule them out.

If no allowed basis sees the varying words then all outcome laws coincide. Otherwise the coin proof requires zero common nonidentity coefficients and **at most one varying word visible per basis**. The full outcome then consists of one biased parity and uniform remaining bits. A setting with no such word returns uniform bits. A single coin of bias $(1+\theta)/2$, plus independent classical randomness, can generate the complete observation of any allowed choice. The detector can move each bias toward the other by up to $v$ in total variation. Overlap proves blindness. In the separated case write $p<q$ for the closest such pair.

Even a randomized adaptive policy with at most $N$ copies can be simulated from $N$ independent such coins. Unused coins can be discarded. For a test $\phi$ with null rejection at most $\delta$, any nonnegative multiplier $t$ gives

$$
E_q\phi\le t\delta+\sum_x(P_q(x)-tP_p(x))_+ .
$$

Choose $t=P_q(S=k')/P_p(S=k')$. Monotonicity of the likelihood ratio reduces the sum to the strict upper-tail difference. The checker evaluates this bound at $N=n-1$. If it is strictly below $1-\beta$, the proposed test attains the minimum hard cap. The comparison includes arbitrary decision rules, optional stopping and adaptive settings within the declared class. It excludes adaptive state preparation, richer measurements and side information. It does not lower-bound expected cost on a favorable instance.

### Numerical independence

The planner walks outward from the binomial mode in units of $2^{-224}$, rounding ratios down. The standard-library checker walks out in units of $2^{-256}$, rounding up. Each recurrence ratio is at most one. Error grows by at most one unit per step. Stopping when the remaining mass per term is at most one unit and enlarging the total error by $(n+2)^2$ units encloses each unnormalized sum. Dividing by intervals enclosing the normalizer yields rational probability bounds. The tests additionally compare both procedures with explicit binomial polynomials.

The confidence limit inverts the randomized upper tail on a grid of spacing $2^{-48}$. A score interval and at most eight Newton steps propose points. Only an integer upper bound on the binomial tail can raise the lower endpoint. A proposal outside the current bracket triggers bisection. This keeps the same one-sided validity even if the initial approximation is poor.

For a fresh assignment the sampler uses the exact positive integer weights obtained by clearing the binary denominators. Two equally likely settings need one independent bit per shot. With more general weights, let $T$ be their sum and $c_i$ the cumulative weights. For each shot draw a uniform 32-bit integer $w$. In most cases the position of $w$ among the cutpoints $\lfloor 2^{32}c_i/T\rfloor$ determines the setting. On equality with any cutpoint draw an independent integer $v$ uniformly from $0$ through $T-1$, then locate $wT+v$ among the boundaries $2^{32}c_i$. This is exactly the full integer experiment because the missing $v$ cannot affect any other cell. Even if many cutpoints share a cell, a tiny term keeps its probability. Seeded simulations retain their original scalar draw order.

Weighted random operator sampling already appears in [Rosalin](https://arxiv.org/abs/2004.06252) and [PennyLane's optimizer](https://github.com/PennyLaneAI/pennylane/blob/v0.40.0/pennylane/optimize/shot_adaptive.py#L230-L236). The optimality calculation uses the classical Neyman–Pearson lemma. The distinctive feature here is a checkable reduction of some physical update decisions to that binary experiment, with a matching achievable test, archive accounting and a reusable directional bound. No literature priority claim is made.

See [early decisions](envelope.md), [measurement reuse](replay.md) and the [benchmark protocol](../benchmarks/decision_protocol.md).
