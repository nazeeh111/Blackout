# Validate a direction using measurements already on disk

A lab measures several local settings on the same preparation. Weeks later someone asks a new question. Ordinary `Lab(log)` can use the whole archive under a simultaneous error budget, even for a question chosen after inspection. When there is an **untouched block**, a stronger option is available. Train on the pilot, freeze a small number of directions, and score each as a single random quantity on the unused block. Other models can then reuse both the directions and the ordinary Pauli intervals.

The point is to preserve correlations. Two sensor errors may cancel on the very same shot. Bounding each sensor separately can lose most of that information.

## A chronological log

~~~python
from blackout import Lab
from blackout.memory import MemorySource

# Replace this CPU example with your untouched ordered Shadows archive.
log = MemorySource(sensors=8, seed=73).archive(1024)
lab = Lab.replay(
    log, pilot=256,
    select=lambda head: head.random_access(method="empirical"),
    max_rank=2, anytime=True, budget=4096, batch=2048,
)
model = lab.random_access()
print(model.decide(.5).status, model.decide(.97).status)
print(lab.costs)
print(lab.verify(model))
~~~

`select` sees only the pilot. The example locks one readout per requested bit. A selector can also return a Pauli coefficient mapping, an `Update`, a pilot comparison, a `Training` from `head.fit` or a list of directions. At most 64 directions and 2,048 distinct words can be locked. Constants and approximation allowances stay with the final comparison. A constant alone needs no test.

**The procedure is a commitment.** Choose the source, acquisition length, split and selection policy before inspecting validation outcomes. Do not try different splits, directions, source labels or restarts on the same validation data and keep the most attractive result. A callback can still access global variables. A digest cannot prove the absence of leakage. If you have already explored the data, use `Lab(log)` instead. All later tasks within the resulting lab may depend on previously returned intervals.

## Separate pilot and validation runs

Aggregate counts have no authentic shot order. Use distinct acquisition records from the same source. This also allows saving a plan before a colleague produces the new block.

~~~python
from blackout import Lab, Lock, Shadows

pilot = Shadows.from_qiskit(
    [{"0": 90, "1": 10}], [[2]], source="ion-A", run="pilot"
)
head = Lab(pilot, budget=2000, anytime=True)
plan = head.lock({"Z0": 1}, {"X0": 1}, shots=800)
plan.save("lock.json")

# This example uses illustrative counts. Supply the entire declared block.
block = Shadows.from_qiskit(
    [{"0": 340, "1": 60}, {"0": 202, "1": 198}],
    [[2], [0]], source="ion-A", run="later",
)
study = Lock.load("lock.json", head).open(block)
study.initial.save("combined.npz")
study.save("study.json")
answer = study.compare({"X0": 0.1, "Z0": 0.9})
answer.save("answer.json")
print(study.verify(answer))
~~~

Use the combined log to reopen this study. Calibration charges add. The larger conditional bias allowance applies to both runs. A lock binds the original pilot including metadata, charge, run intervals, settings, outcomes, the configuration of the lab, the planned terms and the number of validation attempts. Overlap, reversed intervals within a known run, adaptive schedules and incomplete returns are refused. The order of unrelated run IDs is an external commitment. The proof records the joint projection on the locked signs in both the pilot and the validation block. The combined ordinary word bounds require a single fixed, exogenous schedule. Do not choose the validation schedule in response to the pilot outcomes. A request chosen after the pilot belongs in [the adaptive acquisition path](operations.md#ask-once-and-resume). `budget` here covers later adaptive purchases. The pilot and fixed validation block count as archive cost in full.

`blackout verify answer.json` checks the supplied statistics. With the private measurements, run

~~~sh
blackout verify --log combined.npz --from-study study.json answer.json
~~~

The second form reconstructs which words, exposures, losses, scores and calibration charges support the claim. It works for an earlier prefix of a completed study too. It does not need to rerun the optimizer or reconstruct a device identity. Retain the original acquisition logs privately. A proof can include settings, erasures and parity-sign histograms from which outcomes may be recoverable.

## Fixed-schedule evidence

Let $z_j$ denote the ideal mean of Pauli word $j$ and $h$ a vector chosen on the pilot. Restrict it to words with at least one scheduled validation match. `lab.readings` exposes the retained terms and the missing words. An unobserved word has no score. It still contributes its physical uncertainty when the original objective is tested. Let $H=\sum_j|h_j|$ on the retained words. Ignore rows with no scheduled match for this score only. Their physical cost remains. Let $n$ be the active row count.

Choose nonnegative weights $\beta_{ij}$, supported only on the scheduled matches, with column totals

$$\sum_i \beta_{ij}=n|h_j|/H.$$

The planner groups identical match patterns. It alternates column normalization and clipped inverse row scaling five times and finishes with column normalization. This tends to spread the weight among exposures. Only settings and multiplicities may enter this step. It uses no outcome, loss flag, pilot variance estimate from the unused block or assumed uniform inclusion probability. An unusual assignment may yield a weak interval.

For each active shot let $Y_i^+$ be twice the total weight of intact matched signs agreeing with their coefficient, and $Y_i^-$ the analogous quantity for signs disagreeing. A missing sign contributes zero to both. Within-shot dependence is unrestricted. Each statistic is nonnegative and can exceed two. Suppose the conditional mean of every pre-erasure matched parity differs from $z_j$ by at most $b$, conditional on the pilot, the fixed schedule and all earlier observations. Then

$$
\frac{1}{n}\sum_i E_{i-1}Y_i^\pm \le 1 \pm h^\top z/H + b .
$$

This follows by expanding the sign indicator, applying the bias bound, and summing the predetermined column totals. Erasures can only reduce the two nonnegative credits.

For each positive rate $r$ the product of $(1+rY_i)/(1+rE_{i-1}Y_i)$ has expectation one. If the average conditional mean is at most $p$, the arithmetic–geometric mean inequality bounds the product of its denominators by $(1+rp)^n$. Therefore

$$
\frac{1}{15}\sum_{k=-7}^{7}
\frac{\prod_i(1+2^kY_i)}{(1+2^kp)^n}
$$

has expectation at most one at the true upper bound $p$. Invert the monotone statistic at threshold $2/\delta$ to obtain conservative lower cutoffs $t_+$ and $t_-$ on the two upper bounds. This gives the interval

$$
H\left[\max(-1,t_+-1-b),\ \min(1,1+b-t_-)\right].
$$

The test uses the whole fixed block exactly once. It is not a sequential test on arbitrary prefixes of the same validation outcomes. The standalone verifier reconstructs the weights independently, checks sign feasibility by binary elimination, reconciles totals and checks the wealth at each reported cutoff.

For $K$ locked directions each receives $\delta=\alpha/(4K)$. The [word events](lab.md) retain their original simultaneous allowances. New adaptive scores share a quarter of the original study budget, with round $j$ spending $\alpha/[4j(j+1)]$. No independence between the reported directions is needed. The model allows conditional response variation within the specified bound. Replacing the source or declaring a smaller bias after seeing the data invalidates the interpretation.

## Transfer after the lock

Suppose a locked interval for $h^\top z$ has center $d$ and radius $s$, and the ordinary moment box has centers $m_j$ and radii $r_j$. For a new objective $f$ and **any** scalar $a$, an upper bound is

$$
a d+|a|s+\sum_j \big[(f_j-a h_j)m_j+|f_j-a h_j|r_j\big].
$$

This piecewise linear convex function changes slope only at zero and ratios $f_j/h_j$ for nonzero $h_j$. Sorting those breakpoints gives an optimal multiplier for this one-score box problem. The code checks the resulting residual using the full physical support function and keeps the better bound. Repeat with $-f$ for the lower endpoint. The numerical solver can combine other constraints. It need not solve the full constrained problem exactly. The evidence is the explicit inequality that survives verification.

Related work includes [betting for bounded means](https://arxiv.org/abs/2010.09686), [changing conditional means](https://arxiv.org/abs/2210.11133) and [adaptive prediction](https://arxiv.org/abs/2410.15501). The use here depends on precommitment, column conservation and the stated Pauli observation model.
