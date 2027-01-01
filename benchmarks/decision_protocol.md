# A small correction to two large energy terms

This is a development protocol written before running the second set of seeds below. It has no third-party timestamp. The task, error rates and three scales were chosen after testing ideal correlated counts, a contradictory example and the closed-form calculation for one source. No experimental conclusions about a processor are possible from these CPU data.

## The source and the change

A source emits three qubits. A laboratory compares doing nothing with applying two local Pauli gates before reading an energy. The signs and axes of the problem are supplied. The state is unknown to the optimizer. In a canonical frame the measured signs are $A=XXI$, $B=ZZI$ and $C=YYZ$. The gain, or old energy minus new energy, is

$$G=(A-B)/2+\eta C.$$

The reference Hamiltonian is $G/2$. Applying Y on wire 0 and X on wire 2 reverses every term. In other frames transform these gates as well. Both implementations can also use classical sign changes in the readout record. This is a test of measurement efficiency. The update entails no claim of computational advantage.

Use independent seeds 845300 through 845335, twelve each at $\eta=0.01,0.02,0.04$. Randomly permute the three Pauli axes on the pair, choose an independent third-wire axis and randomize all three signs for each source. Use the signed coordinates in the expression above. The joint eigenvalues $a,b,c\in\{-1,+1\}$ specify a Bell state on the pair and a Pauli eigenstate on the third wire. Draw them independently per shot. The four source conditions at each scale are as follows.

| Condition | Replicates | Probability that each of A and B is negative | Mean C | True gain |
|---|---:|---:|---:|---:|
| Aligned | 4 | 0 | 0.5 | $+\eta/2$ |
| Boundary | 2 | 0 | 0 | 0 |
| Reverse | 2 | 0 | −0.5 | $-\eta/2$ |
| Defects | 4 | 0.02 | 0.5 | $+\eta/2$ |

In the last group the correction still helps in expectation. On individual copies large terms can disagree. An approach that silently assumes stabilizers are exact will be vulnerable. Include all outcomes even in this group. No adaptive method has access to the condition or the true error rates. A known-physics specialist can use the signed observable identities.

## Endpoints and comparisons

The null is gain at most zero. The target is gain at least $\eta/2$. Charge every proposal and every attempted measurement. The primary quantities are the decision, total attempts and physical job count under the specified grouping. Record the frequency of false approvals on nulls, missed approvals on alternatives, conflicts and abstentions. Also compare realized mean selected gain on a disjoint common audit of 512 product measurements per term. Use the original reference when the update is withheld. Estimate projected audit gain as zero when the reference remains in place. Compare costs within the four conditions. Report ratios including the audit. Keep the fixed-budget and sequential comparisons separate.

- **Fixed** has no pilot. Use the exact one-sided randomized test of the original gain with 2.5% size and 10% miss probability. Record whether the independent checker establishes the minimum *cap* for these two risks across all states, even allowing adaptive choices of product Pauli bases. This lower bound does not constrain the mean cost of an early stop on one state. Score the test's decision and track any disagreement with a verified positive interval.
- **Envelope** runs `Lab.validation`. Use 24 pilot attempts each on the A and B settings. Read the third wire in the axis appearing in C. Permit a first stage of up to 4,096 copies with 64-shot jobs. Return early upon an established comparison or a determination that the result falls below target. Otherwise use the priced terminal test. The per-study confidence allowance is 2.5%, and the terminal miss setting is 7.5%.
- **Width** gets the same data and choice of which side of the target gap to test first. Use the general `Lab.ask` width planner with the ordinary two-sided anytime score on the first 4,096 copies. Use the same terminal procedure if needed. Both general methods can exploit joint outcomes and physical constraints.
- **Specialist** sees the same pilot. It knows the conditional minimum in closed form. Choose a sign using the pilot and the analytical form for both directions. Bet the full fraction on that score, in the same jobs with the same early risk payment. If unsuccessful, perform a fresh fixed test of the entire gain at the second-round level. A favorable outcome here challenges the value of the general method for an expert who can write a bespoke test.
- **Keep the reference** costs zero further measurements. It never falsely approves and misses all improvements. Label this separately. Neither installing an update nor incurring the cost of the common audit is necessary for this strategy.

The two general methods and specialist allow a million additional attempts per study. The operational tests are at least as conservative in their nominal error payments as the fixed calculation. A numerical abstention or failure to reach a terminal test counts as a non-approval. An individual sensor shot has zero calibration cost in the simulation. Report a sensitivity adding eight trials per pilot block, measurement job and audit setting. Historical development time, job queueing and physical costs are outside this benchmark. Measure CPU time by method, including numerical checks. Record shared simulation and audit work separately and report the process peak memory. Paired initial and audit data are identical for all methods using them. Fresh jobs use independent pseudo-random streams within each source. No trial, method or failed approach may be removed because of its outcome.

On the aligned family also compare to a lower bound on expected copies. Mix the favorable state into a gain-zero null by contaminating it with a simultaneous minimum eigenstate. Any procedure controlling false approvals at 2.5% and accepting the favorable state with probability at least 90% must pay for discriminating that pair. The bound is an analytical reference point. The small sample is insufficient to establish these rates empirically or to rank methods by fractional accuracy differences. See [the test derivation](../docs/power.md).
