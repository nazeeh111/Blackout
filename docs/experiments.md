# When do the measurements pay for themselves?

Blackout makes three different kinds of claims. A **minimum** rules out every smaller cap for specified statistical risks and instruments. A **simulation** counts the attempts a particular training procedure used on generated sources. A **hardware replay** tests code against somebody else's recorded measurements. The latter two can challenge the usefulness of a design. Neither measures the price of a new hardware run.

[Finite limits](#one-update-two-exact-limits) · [Wrong forecasts](#what-if-the-forecast-is-wrong) · [Instrument choice](#choose-the-instrument-from-a-paid-pilot) · [Training and retasking](#learn-two-readouts-then-change-the-task) · [Incompatible measurements](#incompatible-terms-and-imperfect-checks) · [Hardware records](#what-survived-hardware-replay) · [Reproduce](#reproduce)

## One update, two exact limits

Can a laboratory justify replacing two Z detectors by two X detectors to increase the probability of even parity? Start fresh. Require a false approval probability of at most 1.25% on **every** nonpositive gain. Require at least 90% power when the gain is at least $d$ and the two parities would disagree on at most a fraction $d$ of copies if measured together. At this boundary every disagreement favors the update. This deliberately demanding constraint on the alternative is crucial. Use ideal measurements.

| Target gain $d$ | Minimum local copies | Minimum joint copies |
|---:|---:|---:|
| 20% | 307 | 37 |
| 10% | 1,238 | 75 |
| 4% | 7,754 | 190 |
| 2% | 31,024 | 381 |
| 1% | 124,109 | 763 |
| 0.5% | 496,445 | 1,527 |

The [proof](joint.md) allows adaptive choice of local measurements with classical memory. Even arbitrary collective measurements cannot reduce the joint caps shown here. One CNOT per measured pair suffices. The result is about the number of fresh copies for this test. An informative archive, a different power requirement or an imperfect detector changes the calculation.

A [second implementation](../scripts/check_frontier.py) uses different tie probabilities and computes the 1% example from integers without importing Blackout. At 124,108 copies local power is at most 89.99991%. At 762 copies collective power is at most 89.962%. The two achieving tests have at least 90% power. [The machine-readable certificates](../results/limits.json) include the other cases.

### A circuit-selection test

The [first CPU comparison](../benchmarks/joint_protocol.md) compiles a real choice between identity and two Hadamard gates. It uses 32 independent sources with gain and disagreement both 0.01 and 32 null runs near the worst disagreement for the fixed joint rule. Every method also pays for the same 4,096 independent product measurements per source to score the selected circuit. The one-sided library tests retain the reference when they cannot certify the candidate.

| Method | Mean training copies | Including audit | Jobs incl. audit | Approvals out of 32 positives | False approvals out of 32 nulls |
|---|---:|---:|---:|---:|---:|
| Local fixed | 124,109 | 128,205 | 4 | 28 | 0 |
| Joint fixed | 763 | 4,859 | 3 | 28 | 0 |
| Local sequential likelihood ratio | 59,088 | 63,184 | 117.4 | 29 | 0 |

The fixed comparisons used **26.39×** different total budgets for the same number of correct replacements. Both had a known mean selected population gain of 0.004375 across all 64 cases. The noisy shared audits gave 0.00379 and 0.00420 respectively. The sequential local alternative had one more successful replacement and a mean audit gain of 0.00348. These small frequencies do not prove equivalence or a tail probability. The likelihood-ratio comparator has no uniform hard-cap power claim at its safety stop.

### If only some copies can use a CNOT

In the **fresh** problem with a supplied ceiling of 5% disagreement, the [paired test](matched.md) needs at most 6,164 measured copies. A separate certificate rules out fewer than 6,129 even for collective measurements. If only 6,000 CNOTs are available, [mixing the two instruments](gates.md) gives a verified solution at 10,000 copies with 5,965 CNOTs. The lower limit of 5,918 CNOTs uses a different resource model. It permits switching readouts according to past classical outcomes and requires the gate reservation on each copy before measuring it. It excludes quantum memory between copies.

The [seven resource budgets](../results/gates.json) are design calculations. The user-provided ceiling, absence of prior evidence, independence, and ideal detector law distinguish them from an experiment on historical equipment. The offline [example](../examples/gate_budget.py) includes a seeded simulated return and three 12-attempt calibration charges.

## What if the forecast is wrong?

The fixed joint test **missed all eight** additional positives at 5% disagreement when designed assuming 1%. The local fixed and local sequential tests detected seven and eight. The joint rule would need a very unlikely sample with no adverse event. That result motivated the two-sided [adaptive schedule](scheduling.md).

The [follow-up](../benchmarks/adaptive_protocol.md) used 256 new simulations. Costs average **all 64 runs per rate**, 32 positive at gain 0.01 and 32 null. The adaptive trainer had no disagreement forecast. Its worst-case cap increased to 310,506 training copies. It could stop every 512 copies. All three methods include the same 4,096-copy independent audit. The last method receives the actual disagreement rate and both point hypotheses.

![At disagreement 1%, 5%, 25% and 100%, adaptive joint totals are 6120, 12464, 44944 and 133844. Local totals are 73520, 66960, 59712 and 63744.](adaptive.svg)

| Disagreement | Adaptive joint | Local sequential | Informed joint | Adaptive approvals | Local approvals | Informed approvals |
|---:|---:|---:|---:|---:|---:|---:|
| 1% | 6,120 | 73,520 | 4,816 | 32 | 28 | 32 |
| 5% | 12,464 | 66,960 | 7,552 | 32 | 31 | 28 |
| 25% | 44,944 | 59,712 | 20,576 | 32 | 26 | 29 |
| 100% | 133,844 | 63,744 | 56,072 | 32 | 30 | 29 |

Approvals in the table count true positives out of 32. Adaptive joint had zero false approvals and one unresolved null at 100% disagreement. Local sequential made two false approvals, one each at 25% and 100%. Informed joint had none. The mean audit gains across all 256 were 0.00431, 0.00371 and 0.00436 respectively. The informed specialist is cheaper in each of the four rate averages. On full-disagreement nulls alone it used 42,480 against 41,696 local. It assumes information which might itself be expensive to acquire.

The adaptive joint test used 49,343 attempts per case overall against 65,984 local and 22,254 informed. Separating the hypotheses, adaptive joint used 46,148 against 79,560 local on positives and 52,538 against 52,408 local on nulls. Charging eight extra attempts per job changes the means to 50,066, 66,967 and 22,554. Each joint training attempt also uses one CNOT, priced at zero in this comparison. At 1% disagreement the observed ratio against local sequential is 12.01×. At full disagreement the joint protocol costs **2.10× more**. The mean cost comparison can reverse sooner if the gates are expensive. Use a [conditional cost certificate](scheduling.md) to test your billing model.

## Choose the instrument from a paid pilot

The next [272 independent trials](../benchmarks/matched_protocol.md) asked whether a lab could decide what to buy **before seeing the disagreement rate**. Start with 2,048 local Y-pair measurements. Charge all of them. A bound on their parity limits how often XX and ZZ would disagree on the same copy. The [readout chooser](matched.md) compares two verified bills, reserving 1.25 percentage points of the 10% miss allowance for archive uncertainty. None of the proposed controllers gets the true rate. If the target is out of reach, stop.

Every method pays for its measurements, 16 calibration attempts per distinct setting and a common audit with two settings of 2,048 additional copies each. Each group except the last has 32 positive sources at gain 0.01 and 32 nulls. The noisy group shifts the gain in the unfavorable direction by 0.001 on **both** hypotheses, inside a conditional total variation allowance of 0.0005. The independent ideal audit still measures the original objective. Methods without the pilot pay no pilot charge.

| Source group | Chosen by the lab | Choice attempts | Fresh product | Sequential product | True approvals, choice / fresh / sequential | False approvals |
|---|---|---:|---:|---:|---:|---:|
| 1% disagreement | Joint | 9,387 | 128,269 | 78,592 | 32 / 31 / 30 | 1 / 0 / 0 |
| 5% | Joint | 16,470 | 128,269 | 64,144 | 32 / 27 / 27 | 1 / 0 / 0 |
| 5% with error | Joint | 22,557 | 198,080 | 110,160 | 30 / 28 / 28 | 0 / 2 / 0 |
| 100% | Product | 135,656 | 128,269 | 58,528 | 30 / 30 / 29 | 0 / 1 / 0 |
| Zero disagreement, 16 nulls | No further job | 6,192 | 128,269 | 48,320 | — | 0 / 1 / 0 |
| **All 272** | 192 joint, 64 product, 16 skipped | **43,675** | **144,695** | **76,119** | **124 / 116 / 114** | **2 / 4 / 0** |

The [per-trial record](../results/matched.json) includes 128 signals and 144 controls. The choice method used 11,879,561 attempts in total. The fixed and sequential product methods used 39,357,072 and 20,704,256 respectively. At 1% disagreement the ratios of means were **13.66×** against fresh fixed readout and **8.37×** against the sequential comparator. Across all groups those ratios fell to **3.31×** and **1.74×**. At full disagreement the pilot cost extra, the archive debit made the product test longer and the sequential rule won. Its 976-block safety stop has no uniform power guarantee.

Adding eight units per call and half per entangling gate per copy gives mean costs of 47,213, 144,727 and 77,259 units. Mean calls including audit were 4.18, 4.00 and 142.54. The choice method used the same cost assumptions for planning. These are illustrative prices. No QPU, cloud cost or queue measurements enter the calculation.

The selected improvements under the simulator's exact law averaged 0.004559, 0.004265 and 0.004191. The shared audit measured 0.005271, 0.005055 and 0.004594. When both methods select the same circuit, their audit difference vanishes. In the 22 disagreements with fixed product and 20 with sequential product, a joint 95% bound on the **overall mean audit differences**, conditional on the realized selections, gives [−0.000583, 0.001014] and [−0.000084, 0.001438]. With $J$ different selections, $N=272$ trials and 4,096 independent signs per audit the Hoeffding radius is $\sqrt{2J\log(80)/4096}/N$. The factor 80 pays for two tails and two comparisons. Both intervals include zero. They describe audit noise only. They cannot establish equivalence on new trials or an error rate on hardware. The 1.25% size is a probability bound under the model. It does not cap the realized fraction of false approvals in small samples.

## Learn two readouts, then change the task

Here a new question is asked of one stored qubit or one classical bit. The lab learns two independent local decoders for each of 8 or 16 sensors and must decide which resource can win at three different query probabilities. [All 48 CPU sources](../benchmarks/access_protocol.md) include common noise and random angles. There are 24 planar, 12 phase-rotated, six weak and six correlated-label cases. A classical answer must beat the best permitted measurement of the supplied qubit. A quantum answer must beat the optimal one-bit encoder. Each method pays for the archive it uses, all subsequent attempts, and 2,048 additional audit attempts on the balanced task.

| Procedure | Training | Total | With 8 extra per call | All three resolved | Balanced test accuracy |
|---|---:|---:|---:|---:|---:|
| [Locked replay](replay.md) | 1,803 | 3,851 | 3,923 | 48 | 78.70% |
| Replay + offline refinement | 1,803 | 3,851 | 3,923 | 48 | 79.35% |
| Same split, known X/Z probabilities | 1,544 | 3,592 | 3,637 | 48 | 79.47% |
| Refit without the lock | 4,728 | 6,776 | 7,032 | 45 | 78.22% |
| Reused Pauli intervals | 4,032 | 6,080 | 6,128 | 48 | 79.25% |
| Grouped X/Y/Z | 2,000 | 4,048 | 4,109 | 48 | 79.52% |
| Fresh rotated readouts | 5,856 | 7,904 | 8,230 | 32 | 77.33% |
| Rotated plus Y pilot | 1,813 | 3,861 | 3,911 | 48 | 79.52% |
| Restart per task | 14,517 | 16,565 | 17,321 | 32 | 77.31% |
| Restart plus Y pilot | 5,419 | 7,467 | 7,581 | 48 | 79.50% |

Accuracy is the held-out score of the trained **qubit readouts** including controls and unresolved decisions. A different quantity is the accuracy of the selected bit or qubit over all three questions. For refined replay that average is 94.01% under the exact source law. It chose a qubit 36 times and a classical bit 108 times. No wrong resource choice or coverage failure was observed across these methods. An unresolved choice is counted separately. The unassisted restarts exceeded the shared cap on some cases. Among the 32 that resolved, all 32 fit it.

We added refinement **after** observing the shortfall on this cohort. It improved balanced accuracy by 0.65 percentage points without altering any of the 144 choices or acquiring additional data. The operational effect was much smaller. Of the improvement, 0.555 points came from twelve controls where the decision discarded the qubit. On the other 36 sources the average improvement was 0.122 points, with no change on the rotated cases. The exact mean score of the selected resource across the three tasks rose from 93.9891% to 94.0145%. The paired difference in balanced qubit accuracy against restart with a Y pilot is −0.155 points, with a descriptive normal interval of [−0.294, −0.016] points. Against the cheaper split specialist the difference is −0.124 [−0.264, +0.016]. The intervals use the standard error over 48 paired source differences times 1.96. This exploratory comparison falls within the 2-point descriptive tolerance in the protocol. It does not establish equivalence.

All 24 planar cases settled on the original 1,024 shots. On the twelve phase-rotated cases the refined trainer still needed 3,371 training attempts on average for 84.15% balanced accuracy. The split specialist used 2,208 for 85.06%. If assignment probabilities are known and the problem has this precise structure, the specialist is a good choice. The [per-decision data](../results/access.csv) retain the losses as well as the wins.

## Incompatible terms and imperfect checks

A separate [36-source study](../benchmarks/decision_protocol.md) used a small correction hidden by two much larger terms. The automatic [conditional observable](envelope.md) used just 683 training copies on the twelve aligned cases, against 704 for a hand-derived specialist. With defective checks it instead used **330,198** copies against **188,823** for the fixed test. The gamble on an early decision could spend the initial error payment without gaining enough evidence.

| Method over all 36 | Mean training | Including audit | Including 8 extra per call | Positive detections out of 24 |
|---|---:|---:|---:|---:|
| Fixed | 188,823 | 190,359 | 190,407 | 21 |
| Conditional observable | 110,469 | 112,005 | 112,228 | 24 |
| Width planning | 137,014 | 138,550 | 138,937 | 24 |
| Specialist | 111,509 | 113,045 | 113,150 | 24 |

No null was approved. One fixed test crossed its threshold but failed the numerical feasibility check for a positive interval. The table counts statistical detections for the fixed rule. Only 20 would have qualified with that extra deployment check.

The [next 48 sources](../benchmarks/strata_protocol.md) add incompatible X, Y and Z correction terms, rotated signed frames and several defect rates. The new [stratified test](strata.md) learns from the pilot how to divide a repeatable block across terms. It checks a joint bound after every complete block. One comparison uses conventional Neyman allocation with the same stopping test. The paired specialist instead creates gain samples from tuples of independent outcomes.

| Method | Training incl. pilots | Total incl. audit | Calls | Including 8 extra per call | Detected out of 30 | Unresolved |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 188,823 | 190,871 | 8.0 | 190,935 | 27 | 0 |
| Prior workflow | 217,553 | 219,601 | 22.4 | 219,780 | 30 | 4 |
| Stratified | 14,937 | 16,985 | 48.8 | 17,376 | 30 | 0 |
| Stratified, Neyman | 14,511 | 16,559 | 47.7 | 16,940 | 30 | 0 |
| Paired specialist | 77,239 | 79,287 | 78.7 | 79,917 | 30 | 0 |

There were 18 controls and no false positives. The four methods detecting every positive have the same mean selected gain of 0.00422 on shared audits. The prior workflow left four controls unresolved. The ratios of mean attempt counts were 12.93× against that workflow and 4.67× against the paired specialist. The Neyman variant did slightly better. The evidence favors the ability to stop on balanced blocks. It does not show a benefit from the custom allocation over conventional variance allocation. On the twelve aligned cases all four reuse methods had the same **mean** of 608 training copies, with individual totals from 240 to 1,136.

| Source family | Count | Prior total | Stratified total | Neyman total | Paired total |
|---|---:|---:|---:|---:|---:|
| Aligned | 12 | 2,144 | 2,144 | 2,144 | 2,144 |
| Defects | 12 | 313,895 | 24,059 | 24,229 | 106,735 |
| Incompatible axes | 24 | 281,182 | 20,869 | 19,931 | 104,134 |

These are means including the audit. Against the paired specialist, stratification was cheaper on 28 individual sources, tied on 14 and more expensive on six. Its median paired saving was **2,039 attempts**. Three specialist fallbacks to the terminal test (seeds 921407, 921411 and 921415) account for 87.5% of the total saving. All three remain in the comparison.

The initial [decision records](../results/decision.json) and [follow-up records](../results/stratified.json) use the same 512 independent audit copies per term. The follow-up has a three- or five-term gain. A scoring error during development omitted the third wire on the last two terms. All affected held-out scores were regenerated after the correction. The [matrix reference](../tests/test_workloads.py) checks the full observable, gate action and all 27 physical settings on all 84 sources.

## What survived hardware replay?

**IBM Kingston and Phoenix.** On two additional live-correction recordings, train on three input states and test on their opposites. A two-branch randomized channel reduced the recorded mean squared errors from 0.004061 to 0.002596 and from 0.006951 to 0.004358. The unrestricted linear predictor did better on both. A four-branch fit reproduced that predictor as executable circuits. See the [full comparison and predictive bound](process.md) and [36,864-attempt accounting](data.md#single-qubit-output-tomography). The analysis is retrospective.

**IBM Phoenix.** A one-bit decoder learned from 6,144 attempts scored 73.04% on a separate 24,576-attempt job. The best one-bit Pauli frame on the audit counts scored 66.21%. A simple software rule matches the learner. On the Z-heavy task the advantage over frames disappears. [Read the exact information and sampling conditions](phoenix.md). Separately, all 36,864 attempts in a nine-setting calibration supplied a disagreement bound for a hypothetical future experiment. No extra copies were obtained. The [matched test sensitivity grid](phoenix.md#price-a-different-readout-from-the-same-pair-calibration) reuses this calibration and prices both directions of disagreement.

**IonQ Forte.** We reconstructed the published compilation-level histograms and tested an output mask on every eligible record with at least ten measured wires. There are 159 such records in a 645,000-attempt archive. The [protocol](../benchmarks/forte_protocol.md) requires exchangeability within each variant. A classical XOR mask implements the transformation exactly.

| Method | Comparison attempts | Total with pilots and audits | Mean absolute gain error | Selections | Average deployed gain |
|---|---:|---:|---:|---:|---:|
| Fixed direct | 44,600 | 251,300 | 0.01218 | 141 | 0.21384 |
| Sequential specialist | 13,750 | 220,450 | 0.01750 | 139 | 0.21205 |
| Reusable lab | 15,850 | 222,550 | 0.01658 | 141 | 0.21385 |

Every method met the 0.20 gain-width target. None of the selected masks had a negative audit gain. The reusable lab reduced the projected total by 11.4% versus fixed sampling. It cost 0.95% more than the sequential specialist. The original jobs had already run. These are replay costs, subject to the archive assumptions. Historical calibration, omitted submissions and queue time are unknown.

See [the data guide](data.md) for sources and licenses. The [previous release studies](results.md) cover sixteen IBM sessions, controller changes, transfer between tasks and sixteen-wire simulated dynamics. The original full Kolkata recording remains unavailable in this evaluation.

## Compute matters

These are process seconds over **whole cohorts** in a Python 3.12.16, NumPy 2.3.5 development environment with single-thread numerical settings. They include local simulation, planning and checks where called. Process peaks use the operating system high-water mark, shared across methods. Separate runs can differ with caching, libraries and hardware. The timing files are local profiles. Rerun with `--profile` to obtain them on your machine.

| Cohort | CPU seconds by procedure | Peak MiB |
|---|---|---:|
| 64 + 8 joint | Fixed 18.48, joint 11.70, local sequential 0.10, audit 0.01, price grid 1.20 | 45.5 |
| 256 adaptive | Adaptive 15.68, informed 0.17, local sequential 0.31, audit 0.04 | 40.6 |
| Seven copy and gate budgets | Bound search, allocation and verification 13.19 | 48.8 |
| 272 instrument choices | Choose 73.13, fixed 80.47, sequential 0.34, audit 0.03, ten price brackets 7.70 | 50.0 |
| 48 access | Replay 68.82, refined 66.17, split 2.89, refit 207.49, Pauli 1.69, grouped 1.57, rotated 10.28, rotated Y 1.13, restart 24.86, restart Y 3.33 | 53.3 |
| 36 corrections | Envelope 12.04, width 15.23, fixed 13.85, specialist 6.50, setup and audit 0.10 | 43.7 |
| 48 stratified | Prior 30.54, stratified 14.24, Neyman 7.95, fixed 26.19, paired 8.32, setup and audit 0.13 | 41.2 |
| Two channel fits, 14 models each | Kingston 4.29, Phoenix 3.38 | 42.9 |
| Phoenix | Feedback 0.06, price sensitivity 0.42 | 42.2 |
| Forte | Input 1.15, shared setup 3.42, reusable lab 17.92, fixed 0.03, specialist 0.50 | 83.6 |

The access profile times method calls, including evaluation, but excludes common archive generation. CPU time is not elapsed time. The specialist procedures often avoid circuit compilation, feasibility searches, durable verification or general replay. Count that computational penalty as well as the shot savings. No end-to-end cloud bill or hardware execution time is inferred.

### CPU time for one product decision

To measure the cost of converting a price into actual jobs, run the [timing comparison](../benchmarks/readout_timing.py) in two fresh POSIX processes. The scalar control draws one setting at a time and inverts the randomized binomial tail with 48 bisections. The default uses the [exact allocation and faster search](power.md#numerical-independence). Both use independent system randomness. Synthetic counts alternate between favorable and unfavorable sign frequencies rounded to each assigned job size. This isolates the software cost of six decisions. It does not estimate a success probability.

~~~sh
python -m benchmarks.readout_timing --scalar
python -m benchmarks.readout_timing
~~~

Each decision includes planning, assignment, replay of the in-memory checkpoint, QASM generation, count ingestion, verification and selection. Each charges 124,109 measurements plus 32 calibration attempts. Both runs returned three improvements and three regressions. A single local comparison gave the following process times after imports.

| Implementation | First decision | Median of next five | All six | Peak MiB |
|---|---:|---:|---:|---:|
| Scalar | 0.801 s | 0.593 s | 3.763 s | 55.2 |
| Default | 0.253 s | 0.056 s | 0.536 s | 54.5 |

This comparison has equal setting weights, so the default allocator only needs one random bit per shot. The first call fills caches. The study excludes disk, provider and network latency. Results on another machine or a different set of weights may vary. The cohort timings above were recorded during development, before the final CPU changes. Seeded simulations retain the scalar setting draw order for reproducibility.

## Reproduce

From the checked-out version, install with `python -m pip install .`. The independent checks use only Python's standard library.

~~~sh
python -ISB scripts/check_frontier.py
python -ISB scripts/check_gates.py
python -ISB scripts/check_studies.py
python -ISB scripts/check_studies.py --json
python -ISB scripts/check_matched.py --json
python -ISB scripts/adaptive_plot.py
~~~

The frontier script checks the numerical risk certificates at a 1% target. The gates script verifies the full tradeoff table including mixed designs. The studies script checks the supplied machine-readable price witnesses, summary arithmetic, measurement schedules, resource limits and exact source-law controls where available. For the Phoenix sensitivity grid it checks the reported scenarios and numerical consistency only. Regenerate the private proofs on the original data with `--export frame-study` to check the individual offers. The saved tables alone cannot reproduce draws, missing raw records, or runtime. The matched checker validates all ten power certificates, the aggregate bills and the price scenarios. It independently advances the two conditional binomial tails to cross-check power on the pilot-dependent simulated bids. This last numerical check does not prove every receipt came from the stated source. For full simulation, use a POSIX environment with the same package and a new directory.

~~~sh
mkdir experiments-local
python -m benchmarks.joint_limits --out experiments-local/limits.json --profile experiments-local/limits.cpu
python -m benchmarks.gate_budget --out experiments-local/gates.json --profile experiments-local/gates.cpu
python -m benchmarks.adaptive_joint --out experiments-local/adaptive.json --profile experiments-local/adaptive.cpu
python -m benchmarks.matched --work experiments-local/receipts --out experiments-local/matched.json --profile experiments-local/matched.cpu
python -m benchmarks.decision --out experiments-local/decision.json --profile experiments-local/decision.cpu
python -m benchmarks.stratified --work experiments-local/blocks --out experiments-local/stratified.json --profile experiments-local/stratified.cpu
python -m benchmarks.access_study --work experiments-local/access --out experiments-local/access.json --profile experiments-local/access.cpu
python -ISB scripts/access_table.py experiments-local/access.json experiments-local/access.csv
python -m benchmarks.prices --out experiments-local/prices.json
~~~

Use `--start 0 --count 2` for a quick access-study subset. The block, paired and access runners check code and NumPy versions before reusing partial receipts. For the public hardware replays, retrieve the original inputs described in [data.md](data.md), respecting the published terms.

~~~sh
python -m benchmarks.process /path/to/data --out experiments-local/process.json --profile experiments-local/process.cpu
python -m benchmarks.matched --phoenix /path/to/data/bellpair_phoenix_results.json --out experiments-local/paired-replay.json
python -m benchmarks.phoenix /path/to/data --out experiments-local/phoenix.json --profile experiments-local/phoenix.cpu
python benchmarks/forte_readout.py /path/to/data_AQcircuits.json --out experiments-local/forte.json --profile experiments-local/forte.cpu
~~~

The design notes and seeds are versioned development records. They were not externally registered. The methods are compared within their resource models. There is no universal 10–100× reduction or claim of priority.
