# When twelve deadlines behave like one

A researcher wants to test whether a receiver actually needs to keep a quantum system. They schedule many possible calls and demand quick answers. There is a trap. **If one instant falls inside every response window, one fresh delivery can cover them all.** Counting the calls alone can turn a successful Bell test into a false conclusion about storage.

Blackout uses the overlap of closed time intervals to set the benchmark. It also chooses a schedule, supplies a short proof of optimality and turns the final win rate into a lower bound on how far back the receiver's coherent access must reach, subject to the model below.

Try **Lab → Memory test → Test overlapping calls**. Two cases share an interactive time axis. The CPU experiment uses one private call. The other case is a hypothetical variation on published hardware timings. Neither experiment ran on new hardware.

## 1. One sender and a calendar

Nova answers once at time zero. Sol receives a fresh bit at one of a finite set of possible calls $j$ with probabilities $p_j$. His response must be fixed by $b_j$. The [CHSH bits and scoring](memory.md#1-contract) are unchanged. Define $I_j=[a_j,b_j]$. With no access to earlier qubits, $a_j$ is the call time. For a sensitivity test with lookback $h$, $a_j$ is the call time minus $h$. A timestamp at either endpoint is eligible. The referee scores **every** call, including a timeout via a fixed local fallback. Questions and calendar are independent of the resource. Nova has no advance information about $j$.

As in the [fresh-supply model](memory.md), give Nova all her shares and arbitrary quantum processing. Conditional on a common classical seed independent of the experiment, Sol gets a finite sequence of independent quantum blocks at fixed times. A block may have arbitrarily large finite dimension. For a call $j$ allow Sol

1. any classical record of arrivals strictly before $a_j$, made independently of his new bit, even if the record depends on $j$,
2. any joint measurement on the arrivals in $I_j$, chosen using that record, his bit and his call label, and
3. no access to later arrivals.

This grants an ideal instantaneous measurement, and even joint processing within the window. It upper-bounds a station that discards each fresh system after measuring it. The lookback model requires a classical cut at the start of each eligible window. A relay that coherently transfers old information into a new system can violate the cut even if no individual carrier lives very long. A linked quantum source across times, a supplier that reacts to the call, an undisclosed clock signal or a message can also invalidate the result. An experiment has to justify these assumptions.

### The overlap bound

Write $d=(\sqrt2-1)/4$. This is the extra win probability provided by a perfect pair above the ordinary limit of $3/4$. For the specified independent supply,

$$
 \Pr(\text{win})\le \tfrac34+d\,\max_t\sum_{j:\,t\in I_j} p_j.
$$

**Proof.** Fix the seed. Index arrival blocks in time order, grouping simultaneous arrivals together. Use the last-departure projections $D_r$ of the [variance proof](memory.md#4-spending-that-variance-only-once). Let

$$
 w_r=\tfrac12\sum_{x=0}^1 \|D_r A_x\psi\|^2 .
$$

These nonnegative weights sum to at most one. For a fixed possible call group the consecutive blocks inside $I_j$ into one. Its last-departure projection is exactly $\sum_{r:\,t_r\in I_j}D_r$. Indeed the tensor product vector on the group either remains unchanged or has a last factor departing from its initial vector, with the future fixed. Both the preceding record and the untouched future satisfy the hypotheses of the variance argument for this group. If the group is empty, only compatible prior classical answers are available. Hence the conditional excess on call $j$ is at most $d\sum_{r:\,t_r\in I_j} w_r$. The weights are common to every possible call even though the grouping changes. Multiply by $p_j$, interchange the sums and bound the weighted overlap at each delivery time by the largest possible overlap. Average over seeds. This also covers limits of finite strategies.

**Attainment in useful cases.** If a time of maximum overlap is no later than any window's close, supply a perfect pair at that time with Nova's partner available at zero. Use the optimal CHSH measurements in every covering window. For an uncovered window Sol is still early. Measure $Z$ at delivery, save that classical reading and return it at the call. With Nova using $Z,X$ this wins exactly $3/4$. For a window starting before its call in the lookback model, Sol can keep a share until his bit arrives if it is within the allowed history. These strategies need no early announcement of the call for the ordinary zero-lookback case. For positive lookback the model permits Sol to know his own call time. In particular the bound is exact for any uniform schedule of disjoint windows and for a uniform, equally spaced train of equal-length windows. The bound may be loose if the peak comes after an earlier close.

## 2. The best calendar for a fixed calibrated policy

Let $q_j$ denote the stored system's expected score at each window under **one common sender controller**. These could be conservative planning inputs or model predictions. Consider the certified comparison for a chosen probability law

$$
 G(p)=\sum_j p_j q_j -\tfrac34-d\max_t\sum_{j:\,t\in I_j}p_j.
$$

There is always an optimal law uniform on a nonempty collection $U$ of mutually disjoint windows. Its value is

$$
 \max_{U\ \mathrm{disjoint}} \frac{\sum_{j\in U}q_j-d}{|U|}-\tfrac34 .
$$

Here is a direct proof with a certificate. Denote the maximizing fraction before subtracting $3/4$ by $T$. Give each window demand $q_j-T$. Every disjoint set has total demand at most $d$, and a winning set attains $d$. Assign nonnegative prices to a few time instants, sufficient to cover the demand of each window by the prices inside it.

**Why prices of total $d$ exist.** Process windows in order of increasing closing time. Add any positive shortfall of a window at its right endpoint. Let $F_i$ be the total spent after processing the first $i$. For the current window $i$ let $r$ count the prior windows closing strictly before it opens. Already available payment is $F_{i-1}-F_r$. Then $F_i=\max(F_{i-1},F_r+q_i-T)$, precisely the recurrence for the largest demand of a disjoint subset of the first $i$ windows, including the empty set. The final total is $d$.

For **any** distribution, multiply each covering inequality by $p_j$ and sum. The result is $\sum p_j(q_j-T)\le d\max_t\sum_{j:\,t\in I_j}p_j$. Uniform weights on the maximizing set give equality. The fresh benchmark is attained on that set. This optimizes the margin against the overlap **bound**. A different, skewed law could in principle do better against the true physical optimum if the relaxation is loose there.

[The planner](../blackout/windows.py) indexes the interval recurrence by cardinality to find the best set. Its proof contains the winning indices and the prices. The [checker](../verify_windows.py) only checks coverage, the disjoint set, the totals and the stated endpoints. No search is repeated. For $k$ chosen windows, each price row $[t,a,b]$ places $(a+b\sqrt2)/(k\,10^{12})$ at time $t$. This permits exact comparisons with integers. The [tests](../tests/test_windows.py) also exhaust all subsets on 288 seeded small calendars.

### A physical planning example

The [Zurich counts](../data/zurich.json) imply a balanced-setting score of about 75.9341%. Consider a hypothetical receiver that preserves that score at every chosen delay. To beat the disjoint-window ceiling needs at least **12** choices. Use 107.4 ns as a response allowance, borrowing the central Bell trial duration from [Storz, chapter 5](https://www.research-collection.ethz.ch/server/api/core/bitstreams/006af2cc-e045-4e0d-9e40-ec134158de21/content#page=153). The reported light-travel budget is 109.489 ns in the [experiment](https://pmc.ncbi.nlm.nih.gov/articles/PMC10172133/).

Try 12 calls at spacings of 180 ps, starting at zero. The last response is due at 109.38 ns. Every window contains the instant 1.98 ns. The independent supply can reach **85.3553%**, even though a mistaken count of 12 separated slots would suggest a ceiling of **75.8629%**. That difference reverses the projected conclusion. This thought experiment changes the task. It says nothing adverse about the original Bell result.

For disjoint closed windows on a one-picosecond grid, starting no earlier than Nova, the separation between starts must be at least 107,401 ps. A strictly later isolation horizon must be at least 1,288,812 ps. In vacuum that is about **386.38 m** of one-way light travel. This is an idealized planning calculation, with no allowance for synchronization errors, extra latency, measurement uncertainty or lost contrast over a longer distance. The published aggregate does not establish the assumed timing response. An operator could also enforce operational isolation, which would require separate evidence.

## 3. What a measured win fraction would imply

The [fixed-length confidence calculation](protocol.md#4-interpret-the-evidence) gives one lower limit $L$ on mean conditional success. Reuse that single limit for every lookback value, without selecting separate tests. For a fixed uniform schedule of $m$ calls with common allowance $r$, the peak count must be at least the smallest $k$ with $3/4+dk/m\ge L$. Covering $k$ starts needs span at most $h+r$. Let $s_i$ be the sorted starts. Then

$$
 h\ge\max(0,\min_i(s_{i+k-1}-s_i)-r).
$$

If no such $k$ exists, the limit exceeds even the unrestricted quantum score. The auditor uses an outward-rounded ceiling and a conservative integer lower limit. It rounds the logarithm in the confidence radius up to 5.298317367 and the square root up to trillionths. A finite exponential-series check establishes the direction of that rounding. If the input diagnostics fail the lookback report is withheld.

For the included 8,192 **simulated** attempts $L$ is about 78.5118%. Two of eight slots give a ceiling of 77.5888%. The upper bound for three can clear that limit. The closest three calls are 400, 500 and 600 ns, with a response allowance of 70 ns. At 129 ns of lookback no delivery time reaches all three. At 130 ns the instant 470 ns first does. The program reports a necessary **130 ns** within this restricted independent-source alternative. The perfect fresh control and the ordinary control both give zero. The same lower limit cannot identify the physical cause of a violation.

## 4. Run the planner

~~~sh
python3 -m blackout windows examples/windows.json -o geometry.json
python3 verify_windows.py geometry.json
python3 -m blackout windows examples/memory/calibration.json --slack-ps 40000 -o fitted.json
python3 verify_windows.py fitted.json examples/memory/calibration.json
python3 verify_windows.py
~~~

In an [explicit file](../examples/windows.json), each row contains the opening and close in picoseconds, a stored win probability in integer trillionths, and a positive weight for the initial law. All times are relative to the fixed sender. A close must be strictly earlier than the isolation horizon. Indices in the output start at zero. The guarantee refers to those exact supplied scores. It cannot establish that the implied measurements are achievable or the input predictions correct. The verdict uses the exact radical comparison. A margin smaller than one trillionth can round down to zero for display even when the exact sign is positive.

For a [calibration file](../examples/memory/calibration.json), the learner chooses one early controller from the eligible training probes. It freezes those axes, refits each receiver response and rounds each fitted probability down to integer trillionths after floating-point evaluation. The exact calendar certificate starts at that integer table. The checker binds a fit to the full calibration file by its canonical JSON digest. This detects a changed file but cannot authenticate its origin. The angle and tensor check is numerical. The training method is heuristic over early axes. Extra slack extends the allowable readout window, assuming the previous stored measurements still apply. A wider allowance may also exclude late windows. Freeze and validate any new design on independent attempts.

| Extra response time | Optimal chosen slots for these fixed predictions | Predicted margin over the bound |
|---:|---|---:|
| 0 ps | 1, 2, 4, 5, 6, 8, 9, 13 | +5.190 points |
| 29,999 ps | 1, 2, 4, 5, 6, 8, 9, 13 | +5.190 points |
| 30,000 ps | 1, 4, 6, 8, 13 | +4.356 points |
| 145,000 ps | 1, 4, 8, 13 | +3.915 points |
| 850,000 ps | 1 | −2.681 points |

A negative value with one candidate selected can also occur when several eligible windows all intersect. A one-picosecond boundary is useful for testing the code. Real experimental plans must include timing uncertainty and guard bands. [Saved proofs](../results/windows.json) · [Source assumptions](memory.md) · [Calibration and audit](protocol.md).
