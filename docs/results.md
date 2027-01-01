# What did the saved measurements buy?

These are the original Blackout 2.0 studies, retained for reproducibility. See [current experiments](experiments.md) for measurement scheduling, independent circuit tests, random access, feedback and additional hardware replays.

Blackout is a research implementation. The original target was a tenfold to hundredfold reduction in physical measurements at equal performance. **No such general hardware result has been established.** There were zero new QPU submissions. The tables below separate hardware-record replay, independent CPU trials, numerical scaling and fixed-design calculations.

[Run the checks](verification.md) · [Read the protocol](../benchmarks/protocol.md) · [Inspect the source records](data.md)

## 1. A change of measurement policy on archived IBM records

![The lower gain bound for the same Fez policy moves from −0.72 to +4.27 percentage points after 2,048 additional archived XX trials.](demo.svg)

Start with 2,048 YY and 2,048 ZZ measurements from each source. Train two isolated controllers whose task uses X and Z. The archive does not include a single X trial yet. Physical constraints sometimes settle the comparison anyway. When it is unresolved, permit one matched archived batch of 2,048 shots. Refit and evaluate the returned policy using separate XX and ZZ repeats. The per-source classical optimum is exactly 75%.

All sixteen source sessions in four pinned files were included. Eight passed offline, eight selected an XX batch, twelve ultimately passed and four retained the classical policy. Every approved policy cleared the held-out lower test under the modeled conditions.

| Route | Additional shots | Including history | Including held-out checks | Mean projected score |
|---|---:|---:|---:|---:|
| Start again from XX and ZZ | 65,536 | 131,072 | 327,680 | 80.287% |
| Keep YY and ZZ and add XX everywhere | 32,768 | 98,304 | 294,912 | 80.286% |
| Reuse YY and ZZ and request evidence as needed | **16,384** | **81,920** | **278,528** | **80.188%** |
| Fixed classical answers | 0 | 65,536 sunk | No hardware audit needed for the known 75% score | 75.000% |

The reductions against restarting are 75% of incremental shots, 37.5% of training attempts including history, and **15% of total attempts including the common audit**. Against retaining both old bases and acquiring XX everywhere, the last reduction is 5.56%. The comparison uses complete scheduled batches. A method allowed to obtain smaller batches could spend less. No historical calibration or monetary cost was reported in these files.

The mean paired score difference from restarting is −0.100 percentage points. The worst one-sided lower endpoint across sixteen sessions is −0.445 percentage points. With a 0.02 absolute error on every parity, the worst endpoint is −0.666 percentage points and the same decisions passed. This meets a one-percentage-point tolerance in the stated model. The scores are not exactly equal. Holdout arithmetic charges the unobserved cross terms at their worst-case magnitude. A union allocation of $0.05/256$ per check covers the two bias scenarios, separate fitting procedures and held-out comparisons. See the [trial ledger](../results/replay.json).

**Strong alternative.** On these diagonal records a specialist can intersect a rectangle with the projected Bell-state tetrahedron and find its nearest point to the origin. Bilateral Pauli averaging preserves the three diagonal correlations and removes unnecessary cross terms. The [separate implementation](../scripts/check_replay.py) reproduces the decisions and shot totals. The largest difference between a reported accepted lower guarantee and the specialized robust optimum was below $3.0\times10^{-7}$ in either scenario. There is no observed copy advantage over this analytic alternative. The general solver also accepts noncommuting, mixed-axis and higher-weight terms.

These are counterfactual replays. The matching records were collected already, sometimes in another order. Sessions can share devices and pairs. They are not sixteen independent processors, and the published study raises nonstationarity concerns. Any claim about prospective savings would need a controlled hardware trial.

### Two other uses of experimental records

On the original four-control menu, a policy fitted to Fez's round-robin schedule projects to 81.197% on its blocked schedule. A new three-input task projects to 95.444% against a classical optimum of 94.805%. This second point estimate does not establish a significant gain on its own. On Torino, the finite-menu test certifies classical sufficiency under its assumptions. The Zurich published aggregate has no chronological holdout.

The [decoder experiment](../results/decoder.json) learns a rotation before a Bell decoder using only rotated-control parity totals. The whole unmeasured YY term cancels. On the other schedule, improvements over the **uncorrected** decoder have lower endpoints of 10.33 and 10.12 percentage points for Fez and Torino. Against the known $\pi/4$ alignment, Fez is inconclusive. Torino's lower endpoint is only 0.011 percentage points, and both comparisons are inconclusive with 0.02 parity bias. Each fit used 24,576 archived shots and each schedule check used 24,576. These are the same rotated records as the control-menu example. Do not add them again as new hardware trials. Decoder intervals are exploratory, per source and configuration.

## 2. Eleven changing tasks on one source

Two independent groups of 48 CPU campaigns used disjoint seeds. Each source served eleven cost ratios. We tested five fixed measurement budgets per controller method. The target was mean error from the analytical optimum at most 0.005 in success probability, with at least 90% of source campaigns within 0.01. This threshold uses the known generator in the simulator. The table reports the first tested budget meeting it and the projected score from a separate sample. These are grid crossings. They do not resolve what happened between budgets.

| Source and method | Fit shots | With audit | Held-out mean | Worse than classical |
|---|---:|---:|---:|---:|
| Equal axes, combined method retrained | 183,040 | 199,488 | 79.878% | 0 / 528 |
| Equal axes, combined method reused | 4,288 | 20,736 | 79.693% | 0 / 528 |
| Equal axes, full angular fit reused | 16,640 | 33,088 | 79.883% | 0 / 528 |
| Equal axes, unguarded fit reused | 1,152 | 17,600 | 79.948% | 31 / 528 |
| Unequal axes, combined method retrained | 183,040 | 199,488 | 79.065% | 0 / 528 |
| Unequal axes, combined method reused | 16,640 | 33,088 | 79.093% | 0 / 528 |
| Unequal axes, full angular fit reused | 16,640 | 33,088 | 79.134% | 0 / 528 |
| Unequal axes, unguarded fit reused | 1,152 | 17,600 | 79.051% | 24 / 528 |

At those different first-crossing costs, the combined selector's paired held-out score difference against retraining was **−0.1851 percentage points** on equal axes, with a descriptive campaign standard error of 0.0384 points. On unequal axes the difference was +0.0274 points, with a standard error of 0.0142 points. The equal-axis selector cleared the per-source accuracy requirement on 44 of 48 campaigns, exactly the minimum. These are exploratory crossing comparisons. The same-prefix differences in the JSON answer a different question.

The **combined method** divides its error budget between the shared-frame bound and the unrestricted angular fit and selects by certified lower score. It was added after looking at these two sweeps separately. Treat these combined-method figures as exploratory. The shared-frame bound alone needed 65,856 shots on unequal axes. The direct angular method is stronger there. Both reuse and fresh versions of each method are reported at every budget.

At the first tested target, the combined method used about 42.7× fewer training shots on equal axes, or **9.62× with the audit**. On unequal axes these ratios were 11× and **6.03×**. An important part of the ratio is the choice to retrain eleven times. A lab already saving a sufficient tomographic archive can reuse that archive too. The confirmation grid is coarse. A difference of a few marginal approvals can shift the observed crossing by a whole grid step. Use the full curves and compare equal budgets before making a purchase decision.

The training observation model includes 0.96 sensitivity, absolute parity drift up to 0.004, random losses and 16 calibration attempts per setting acquisition. Calibration counts are charged assumptions. We did not fit a hardware error model from those 16 attempts. The independent audit uses **ideal readout** with unit sensitivity, no drift and no losses. We still charge 16 calibration attempts on each of its four settings, for 16,448 audit attempts per campaign. All methods share the same test sample within a campaign. Held-out projections within a source are correlated. The reported standard errors use the campaign as the unit. The classical alternative uses zero training shots and misses the aggregate target in both groups. The unguarded plug-in method meets the average target cheaply but sometimes selects a policy that is worse than the optimal classical table on the true source.

The [equal-axis aggregate](../results/transfer.json) and [unequal-axis aggregate](../results/anisotropic.json) include per-method CPU time, costs, rates, interval misses for the frame procedures and paired standard errors. The corresponding [equal-axis rows](../results/transfer.csv) and [unequal-axis rows](../results/anisotropic.csv) are numerical trial summaries, with no raw outcomes. Timing covers method-specific fitting and scoring on the stored histories. Wall time includes constructing the simulated panel. Neither is a hardware queue measurement. See the [confirmation protocol](../benchmarks/confirmation.md).

### Fresh CPU comparison with early stopping and a noisy audit

The [fixed follow-up](../benchmarks/stop.md) alternates equal and unequal axes on 96 new seeds. We froze the combined selector before this evaluation. Each method can stop a task as soon as it adopts a controller or establishes that the classical alternative suffices. The cap is 4,096 attempts per control. Independent evaluation also suffers attenuation, random erasures and drift. An audit uses four increments with calibration, costing 16,640 attempts. The trial unit is one source serving all eleven tasks.

| Method | Mean training attempts | With audit | Noisy audit score | Campaigns within one point |
|---|---:|---:|---:|---:|
| Retrain per task | 137,890 | 154,530 | 79.723% | 92 / 96 |
| Share the history | 15,482 | 32,122 | 79.759% | 95 / 96 |

Both methods met the target. Reuse spent **8.91× fewer training attempts** or **4.81× fewer including the audit**. The mean paired audit difference was +0.0359 percentage points with descriptive standard error 0.0197 points. Neither procedure selected a policy below the classical score on any of these simulated truths. Of 1,056 shared-history decisions, 310 adopted a replacement, 384 certified a classical solution, and 362 hit the cap and fell back. The last two outcomes should not be merged into a claim of classical optimality.

The [summary](../results/stopping.json) and [individual early stops](../results/stopping.jsonl) include paid calibration, erasures and setting counts. The aggregate advantage comes in large part from measuring a common source once across eleven related questions. It does not hold against every alternative, as the no-guard and analytic comparisons above show.

## 3. Learning a sixteen-wire circuit from two preparations

The CPU study samples classical shadows from a known one-layer model and withholds its parameters from the learner. Evaluation compares 48 local Bloch coordinates on twenty new product inputs per trial. Error is the root mean square over these coordinates and inputs, averaged over trials. Lower is better.

| Training objective | 24 new trials | 12 readout trials | 10 development trials |
|---|---:|---:|---:|
| Singles only, initialized at zero | 0.02060 | 0.04228 | 0.01840 |
| Equal weights on singles and selected pairs | 0.02098 | 0.03137 | 0.01974 |
| Weighted local fit, competing starts | 0.01695 | 0.02915 | 0.01645 |
| Weighted fit plus one empirical Fisher correction | **0.01397** | **0.02106** | 0.01334 |
| Full likelihood optimization | — | — | 0.01304 |

There were 6,552 training and 1,640 audit attempts per standard trial. The readout trials used 3,276 training and 820 audit attempts with 2.5% independent symmetric readout error. Only the likelihood correction was given the actual readout rate in that stress test. This is a known-model sensitivity experiment. It does not isolate the algorithmic advantage of that correction.

On the 24 new seeds the full procedure beat the single-site fit in 23 cases and reduced mean test error by 32.17%. The correction alone reduced error from the weighted starting fit by 17.54% and helped in 22 of 24 cases. Its paired RMSE change was −0.002972 with a descriptive standard error of 0.000513. Average CPU time was 0.201 s versus 0.024 s for singles and 0.040 s for the weighted fit. On the development seeds the correction averaged 0.214 s versus 1.484 s for full fitting. Recorded process peaks include Python, NumPy, all comparison methods and input arrays. The 24-trial job peaked at about 42.2 MiB. Wall time varied with the host. Use the [24-trial records](../results/refinement.json), [readout stress test](../results/readout.json) and [development records](../results/full-strings.json) for the individual fits and failed line searches.

**What failed during development.** One early likelihood fit got trapped with 0.1301 error despite convergence. A Z-only initialization on a nearly redundant pair of inputs was off by more than a radian on one site. The first local refinement inherited two more poor starts on a separate development sweep. The current initializer combines both transverse axes with Z and tries an identity start on the weighted objective. The [regression suite](../tests/test_refinement.py) retains all three difficult seeds. The 24 new trials above were run after this change. No challenging trial was deleted from that panel.

[Separate scaling checks](../results/dynamics.json) compare local summaries and a simple per-site affine correction on another ten simulated chains. The affine baseline can overfit two probes. A structured classical learner can use the same model as Blackout. The exact factor engine differentiated a 1,024-wire star and chain with 2,047 parameters, without allocating a statevector. This measures gradient execution on an analytically tractable model. The scaling run used **zero** measured copies and supplies no evidence of hardware performance or large-width generalization.

The public IBM Kolkata archive could not be downloaded in the development environment. A [local adapter and published one-wire check](data.md) are provided. All of the sixteen-wire learning results in this section are simulations.

## 4. How much does an entangling readout buy?

For a fixed unbiased estimate of $ZZ+XX$ at the declared variance target 0.00100001 with no old records, the [calculation](../results/joint.json) gives 4,000 ideal product shots. Under unknown YY, the ideal joint analyser also needs 4,000. With 0.95 sensitivity and no calibration it needs 4,322. In a favorable hypothetical calibration returning 230 positive YY signs out of 256 at unit sensitivity, the 0.95 analyser needs 1,194 total copies including calibration. The assumed one-sided calibration failure probability is 0.01. A calibration of 128 positives out of 256 yields a less favorable 2,872 total. These are numerical design scenarios, not hardware outcomes. The [mathematical comparison](design.md) covers one contrast, specific noise assumptions and uniform unbiasedness.

## Reproduce

Install the checked-out package, then use a fresh local output directory. CPU time, wall time and process memory depend on the machine. Avoid comparing absolute timings across systems.

~~~sh
mkdir my-results
python benchmarks/replay.py --out my-results/replay.json
python -ISB scripts/check_replay.py my-results/replay.json
python benchmarks/decoder.py --out my-results/decoder.json
python benchmarks/transfer.py --out my-results/transfer.json --rows my-results/transfer.csv
python benchmarks/transfer.py --seed 601333 --unequal --out my-results/anisotropic.json --rows my-results/anisotropic.csv
python benchmarks/stopping.py --out my-results/stopping.json
python benchmarks/full_strings.py --out my-results/full-strings.json
python benchmarks/full_strings.py --seed 705131 --trials 24 --skip-full --out my-results/refinement.json
python benchmarks/full_strings.py --seed 919871 --trials 12 --shots 2048 --readout .025 --skip-full --out my-results/readout.json
python benchmarks/dynamics.py --out my-results/dynamics.json
python benchmarks/joint.py --out my-results/joint.json
~~~

Use a POSIX system for the process-memory benchmark. The training library itself uses no POSIX process APIs. For a fast check of the shipped measurements and aggregate arithmetic use [the independent verification commands](verification.md).
