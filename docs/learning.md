# When a unique answer is wrong

A timing policy can improve performance even when the model that suggested it is false. The distinction matters when a future agent is meant to act on a learned rule.

## Two learners, different information

The [program learner](../blackout/contrarian.py) compares 64 joint schedules and fits signs and physical rotations to the empirical game. It knows that measured and ordinary outputs occupy different beats. It does not know the distribution's special factorization.

The [structural learner](../blackout/identify.py) knows the forecast family. It scans three choices of late preview on each wing and two echo orderings per side. The two early settings can be ordered by preview index without loss because a simultaneous relabelling of a wing's two settings is absorbed by output signs and echo ordering. This leaves 36 candidate templates.

Each observed edge must connect two informative coordinates or two ordinary ones. Remove the template parity from the observed sign. The remaining edge sign must factor into one sign per endpoint. Choose an arbitrary root sign and propagate it over each connected component, rejecting contradictions. Every unobserved edge remains unknown.

An edge whose two endpoints are in different observed components can have either sign after flipping all signs in one component. If any permitted edge has this ambiguity, abstain. Otherwise compare the complete signed support predicted by all feasible templates. Report a unique support only if they agree. Within the stipulated family this also determines an optimal policy. A unique signed support does not determine absolute weights outside that family.

## Ablation

The 32 unseen worlds are generator seeds 350–381. The early pilot study used the same logging seed 71 across all missions and nested prefixes across budgets. This creates correlated samples. The comparison below uses separate logging seeds 1000–1031, one for each world. Budget rows still share prefixes. No confidence interval for generic mission performance follows from these 32 designed cases.

| Flights per world | Mean program score | Programs above 93⅓% | First consistent fit attains ideal | Unique supports |
|---:|---:|---:|---:|---:|
| 64 | 91.673% | 4 / 32 | 30 / 32 | 27 / 32 |
| 256 | 93.563% | 29 / 32 | 32 / 32 | 32 / 32 |
| 1,024 | 94.011% | 32 / 32 | 32 / 32 | 32 / 32 |
| 4,096 | 94.117% | 32 / 32 | 32 / 32 | 32 / 32 |

The first consistent fit is diagnostic. It can be right without being justified. The implementation checks ideal attainment within $10^{-10}$ because the analytic bisectors are rounded to rational unit axes. With seed 71 shared across missions, the respective first-row counts above the fixed-time bound and at the ideal first fit were 0 and 32. Structural knowledge changes the sample requirement much more than small differences between optimizers.

### Misspecification control

Give every previously absent crossing small nonzero traffic. Of 32 such worlds, seven contradict the assumed family by 64 flights. Six remain ambiguous and **19 appear unique**. At 256 flights, 27 are rejected. All 32 are rejected by 1,024. These are conditional consistency checks. They cannot certify an unknown environment as belonging to the family.

## Testing the decision independently

In each of the 64 possible 64-flight cases, freeze a program only on a unique fit. Then draw 25,000 independent new questions in the simulator. Reconstruct the exact expected success probability for each held-out question from the frozen axes, with 97% contrast and a cost of 0.002 wins per attempt. The test concerns the input distribution under that physical model. It does not test a device.

Let $f^*$ be a best classical manual for the true population. On each independent trial let $X$ be the frozen program's modeled win probability minus the win indicator of $f^*$ and the constant price. Its range has length at most 2. The observed score difference against the *empirically best* manual is no larger than the observed difference against $f^*$. Therefore the one-sided Hoeffding lower limit is the empirical difference against the best manual minus

$$ \sqrt{2\log(1/\alpha)/N}. $$

There is no multiplier for the number of classical manuals. A failure against the empirical maximum would imply a deviation for the one fixed population comparator. This argument does require freezing the learned program before looking at these test questions. For 64 possible program tests we set $\alpha=0.05/64$, yielding a penalty of about 0.02392. The union bound controls the family of 64 tests under the assumed independent-question sampling process. Pseudorandom simulation implements this model. No statement of physical confidence follows.

All 27 unique in-family fits have positive lower bounds. All 19 apparently unique out-of-family fits show contradictory events on the independent logs. **All 19 nevertheless have positive score bounds.** A performance certificate is not a certificate that the inferred mechanism is correct. A host relying on family membership must reject that inference independently.

This calculation does not apply to correlated trace arrivals, adaptively stopped tests, trials selected by their outcomes, or the historical aggregate acting as a new sample. For those, choose a test appropriate to the acquisition process.

See [training logs and ablations](../results/identification.json), [fresh counts and claims](../results/holdout.json), [the standalone API](interfaces.md) and [the conditional model](forecast.md).
