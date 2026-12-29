# A clock test for a quantum memory

**Use case.** A team must decide whether to integrate a storage element or provision a stream of fresh independent pairs. A four-setting correlation score at one delay cannot answer that question. Fix the first measurement and randomize the deadline of the second. Estimate useful delays from calibration counts. Then compare a frozen measurement policy against an upper bound for **arbitrarily many** fresh independent quantum systems available just in time, with classical storage of earlier results.

This is an offline experiment designer. The files here are CPU examples with simulated clocks. No test is run against an external system. You can export local settings, keep trial acquisition in your own facility and analyze a complete CSV afterwards. The [memory theorem](memory.md) defines the resource model and gives a proof. [wiring.md](wiring.md) shows why the quantum restriction matters.

## Quick start

From the source folder, run

~~~sh
python3 -B -m blackout memory examples/memory/calibration.json
python3 -B -m blackout memory-audit examples/memory/calibration.json examples/memory/plan.json examples/memory/cpu.csv --cpu
python3 -B verify_memory.py
~~~

The first prints the plan. Use `-o fresh-plan.json` to freeze a new one. The second takes all attempts in acquisition order. Omit `--cpu` on an external ledger, which remains unverified. The last checks all four supplied ledgers, conditional bounds, model scores and symbolic wirings without importing the learner. The three controls reuse the same random schedules for comparison. They are diagnostics and do not add independent replications.

### Result of the included simulation

| Quantity | Value |
|---|---:|
| Candidate delays | 24 |
| Finish before the communication horizon | 17 |
| Selected delays in nanoseconds | 100, 200, 400, 500, 600, 800, 900, 1300 |
| Exact best fresh independent supply, rounded up | 76.29442% |
| Fitted score before evaluation | 81.4840% |
| Feasible fit below the model relaxation by at most | 0.0013 percentage points |
| Expected score under the hidden simulator | 81.3487% |
| Learned receiver, 8,192 fresh attempts | 6,579 wins, 80.3101% |
| Optimal fresh supply strategy sampled on the same schedule | 6,236 wins, 76.1230% |
| Same memory with uncorrected phase | 4,045 wins, 49.3774% |
| Local constant answers | 6,179 wins, 75.4272% |

The last four rows are random samples. The local constant controller can clear 75% by chance. The theoretical comparison uses the actual distribution and all eligible policies, including those that ignore the equipment.

We generated 393,216 paired calibration attempts. Each slot has 2,048 attempts for each of eight probes. These exploratory data are separate from all 8,192 evaluation attempts. Calibration seed 1942, question seed 38146 and detector seed 60023 reproduce the included case. The nominal pair availability is 96.5%. Detection probability is 98.8% per wing. Each detected output independently arrives late with probability 0.4% and undergoes a sign error with probability 0.4%. Visibility starts at 98.7% and decays exponentially with an 11,500 ns time constant. At slots 3, 7, 10 and 11 a simulated disturbance multiplies it by 0.72. The unknown phase in radians is $0.73j+0.004j^2$ for slot index $j$. The learner sees only the calibration counts. [Generator](../experiments/memory.py) · [results](../results/memory.json).

Shortening the coherence time to 1,820 ns and lowering initial visibility to 91% caused the learner to recommend holding off. Zero contrast did too. Under a different quadratic phase law, frozen expected performance fell to 58.26%. New calibration restored 81.61%. This tests refitting inside a structured correlation model. A physical prototype should also track changes during acquisition.

## 1. Supply calibration counts

Copy the [format example](../examples/memory/calibration.json). Set the source field to `external-unverified` for external data, use a unique run identifier, and choose the timing parameters in integer nanoseconds. A slot is a positive integer multiple of the base step. The response allowance is positive and strictly shorter than a step. The isolation horizon must be an independently justified **lower bound** on the earliest remote information arrival measured from Nova's setting choice. Include worst-case clock skew, readout and control overhead. Never rely on network mean latency as a physical guarantee.

At each candidate slot, measure the four coordinate pairs ZZ, ZX, XZ and XX in that order. At each pair collect counts for both signs of Nova's axis. Each row is [matches with positive axis, all positive-axis attempts, matches with negative axis, all negative-axis attempts]. Both totals must be positive. Reverse the physical measurement axis or reverse valid measurement signs while **keeping the fallback +1 unchanged**. Balance and randomize settings during acquisition to limit drift. The probe records must include unheralded pairs, no-click events, and timeouts using the same fallback as evaluation.

For a homogeneous trial the model for the mean output product is

$$g_j+u(\alpha)^T C_j u(\beta),\qquad u(t)=(\cos t,\sin t).$$

Here $g_j$ is a constant offset. $C_j$ is a real two-by-two correlation matrix. The program uses half the difference of the two empirical correlations for each matrix entry. The offset is the average of the four half-sums. The two controls must be jointly possible **across all deadlines**. Put $G=\max_j |g_j|$ over all eligible slots. Scale down each matrix as needed so that its largest singular value is at most $1-G$. A separate limit of $1-|g_j|$ for each slot can require Nova to know Sol's hidden deadline and is insufficient.

Here is a joint realization. With shared probability $G$, Nova sends +1 and Sol chooses his product mean $g_j/G$ using only his slot and a local coin. Otherwise use a Bell pair with a common Nova spin frame. Sol locally mixes orthogonal frames yielding $C_j/(1-G)$. A real contraction is a convex combination of orthogonal matrices by taking its singular value decomposition and mixing sign flips in the singular basis. Omit zero-probability branches. This gives one physical correlation fit, with no claim to reconstruct a device's state or its individual marginals. A large constant offset on one eligible slot can make this sufficient condition conservative across the whole set. No scaling was necessary on the released calibration.

## 2. Select a timing distribution and learn both controls

The optimizer discards any slot whose final answer could arrive at or after the isolation horizon. It uses a single pair of early axes for all slots. Each later pair of axes depends only on slot and local setting. All angles are in radians from Z towards X. A computational-basis measurement after $R_y(-\alpha)$ implements a requested measurement.

Suppose a fixed measurement policy scores $s_j$ at each usable time. Let $d=(\sqrt2-1)/4$. The margin to maximize is
$$\sum_j p_j s_j-3/4-d\max_j p_j.$$

**It suffices to choose a uniform subset.** Sort slots by score. Exchanging probabilities puts the largest mass on the best score without changing the penalty. Every such decreasing probability vector is a mixture of uniform prefixes with weights $m(p_m-p_{m+1})$, setting the final extra probability to zero. Both parts of the objective are linear on this ordered region. One prefix is at least as good as the mixture. This holds after joint optimization over policies too. For the winning subset, the fixed-supply bound is tight since its earliest slot is a maximizer. This proves optimality of the distributional form for the stated **margin to the bound**. It does not assert that the bound is attainable for every conceivable competing law.

Write the early measurement directions as $\cos\theta\,u\pm\sin\theta\,v$ in an orthonormal basis. Respond on the right along $C_j^Tu,C_j^Tv$ normalized. For any fixed support the best half-angle $\theta$ follows from the ratio of the mean lengths of these two vectors. The numerical learner searches 64 basis orientations and 65 trial half-angles, sorts the slots, considers every prefix and refits the half-angle analytically. The resulting physical angles give a lower bound in the model. A separate relaxation lets Nova know the slot and optimize independently. Its per-slot score is $1/2+(g_j+\|C_j\|_F)/4$, where the last norm is the square root of the sum of the four squared entries. This follows by Cauchy–Schwarz and invariance of that sum under basis changes. Sorting these relaxed values gives an upper bound on the modeled margin with the **original** penalty held fixed. These are floating-point fit diagnostics. Only the clock comparison uses the dimension-independent proof.

The returned plan says **hold** when the fitted score cannot clear the cap. A **test** recommendation is an invitation to acquire independent data, with no promise of a positive result. Archive the calibration file and freeze the plan, sample size and all data-handling decisions before the run. The digest helps catch accidental edits. It cannot show when a plan was chosen.

## 3. Collect a fresh chronological ledger

1. Distribute resources with their assignment fixed before the independently randomized setting choices. Log each attempt from a trusted external referee. A publicly known herald must precede the schedule and both settings. No remote message is allowed through closure.
2. In **every** attempt draw the slot uniformly over the listed subset, independently of all resource states, seeds, heralds, earlier trials and the pilots. Nova must not know the sampled slot. Draw fresh independent fair bits at the two local calls. The schedule and these bits are never taken from the calibration file. Never give the experimental devices a predictable pseudorandom schedule. A separated setup needs independent trusted setting sources.
3. Nova receives only her local bit and the two numbers in the early table. Sol receives only his bit and the two numbers under his local slot in the late table. The instrument returns +1 or −1. With no herald both answer +1. A lost or late local output defaults to +1 without consulting the other controller. The referee scores $ab=(-1)^{xy}$. Make output deadlines irreversible in the apparatus.
4. Save all attempts as UTF-8 CSV with the header below. The example shows a returned pair, an unavailable pair, and one lost output.

~~~csv
seq,slot,x,y,herald,a,b,a_ns,b_ns
1,1,0,1,1,1,1,52,152
2,4,1,0,0,0,0,-1,-1
3,8,0,0,1,-1,0,52,-1
~~~

Sequence numbers start at one. Times are integer nanoseconds from Nova's setting within each trial. The second setting occurs at the slot number times the base step. A zero detector value requires time −1. If the pair is unavailable both values must be zero. A nonzero answer earlier than the associated setting invalidates the run. A response later than the allowed interval is retained and scored using the local fallback. Record the measured time, even if it is late. The deadline endpoint is included. The auditor rejects missing attempts, extra attempts and reordered sequence numbers. It checks for gross schedule anomalies, including adjacent repetitions. Passing these diagnostics does not establish isolation, schedule independence, source factorization or accurate timestamps.

The reference [trial file](../examples/memory/cpu.csv) had 270 unavailable pairs, 190 missing detector outputs on available pairs and 77 late outputs. All attempts contributed to the score. The two control measurements in the earliest-slot strategy are simulated on a perfect pair. For a later call, Sol measured at the earliest slot and returns the stored classical answer at his actual call. The CSV records **response** times, so apparatus-level measurement times and raw instrument records must be kept separately.

## 4. Interpret the evidence

A case-specific ceiling $u=3/4+d/m$ is rounded **up** to trillionths using integer arithmetic. The fitted win rate is rounded down to eight decimals and clipped below by the ceiling, giving a fixed alternative $q$. Start with capital one. Each win multiplies by $q/u$, each loss by $(1-q)/(1-u)$. If, conditional on the entire past, the next trial obeys the independent-supply null, the multiplier has expectation at most one. Flooring to 24 decimal places and capping at $10^{30}$ can only reduce capital. Under that null the probability of ever reaching 200 is at most 1/200 by the nonnegative supermartingale maximal inequality. The first CPU example crossed at attempt 561. We still score all attempts.

The remaining 1/200 error allocation is for a **fixed final length** diagnostic. For observed win fraction $w$ over $N$ attempts,

$$L=\max(0,w-\sqrt{\log(200)/(2N)})$$

is a one-sided lower confidence bound on the average conditional win probability. Apply the bounded-differences exponential inequality to each win indicator minus its conditional expectation. Each increment has conditional range of length one. The two checks together spend at most 1% error probability on the specified run. They do not require independently distributed outcomes. They require fresh questions and the respective per-trial assumptions. A newly selected run, a hidden restart or a scan across many devices needs a new error allocation.

**Stress tests.** In the CPU example $L=78.5118\%$. This is 2.2173 percentage points above the ceiling. It illustrates the following conditional tests.

- If a source deviation can add at most $\varepsilon$ to the conditional win probability on average, an excess greater than $\varepsilon$ is still unexplained by that relaxed null. For instance, a trace-distance bound to the specified independent-source model with all else fixed gives this kind of additive bound by the operational meaning of trace distance.
- If a fraction of the conditional probability mass can behave arbitrarily, even perfectly, and the rest obeys the usual bound, the minimum unrestricted fraction compatible with $L$ is $\max(0,L-u)/(1-u)$. This is about 9.35% here. This mixture model does not let a controller remove unfavorable results after observing them.
- If the only deviation is advance classical timing information given also to the supplier, condition the theorem on that information. Assume the setting bits remain fresh and the blocks satisfy the same product hypothesis conditional on the information. The best mean chance of guessing the exact slot would have to be at least $\max(0,(L-3/4)/d)$, about 33.91% here compared with 12.5% without leakage. A result above one would reject even this timing explanation.

These three transformations reuse one lower bound. They are sensitivity calculations for different models. They do not diagnose which assumption failed. None of these numbers provides evidence about a physical device in the CPU run. The statistical ideas are related to [test factors in Bell experiments](https://www.nist.gov/publications/asymptotically-optimal-confidences-rejecting-local-realism) and [time-uniform bounds via nonnegative supermartingales](https://arxiv.org/abs/1808.03204).

## What a test can decide

A failure to cross is inconclusive. It may reflect a weak memory, insufficient attempts, calibration drift or a misunderstood signal. A crossing with a sound acquisition protocol is evidence against the specified independent-supply model. It does not identify a hardware architecture or rule out prior routing of a partner, correlated sources or hidden messages. On a single processor, a delayed measurement sequence is a useful calibration exercise. Its controller normally has both settings and can coordinate operations. That is not an isolated memory witness.

## Finite response windows

The uniform call ceiling assumes distinct, non-overlapping periods for coherent access. The auditor also reports a conditional minimum lookback in nanoseconds using the same final-length limit. This output is suppressed on anomalous inputs. Use the [window planner](windows.md) if several possible calls could share an eligible delivery. It accounts for both endpoints. An overlap of even one instant matters to a competitor with ideal readout.
