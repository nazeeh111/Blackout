# A two-setting processor as an instrument

A good device can be a poor match for a particular mission. Conversely, an imperfect device can help if the compiler uses ordinary actions on the easy inputs. We can ask a sharper question. Does a table of four observed correlations contain **anything a shared classical coin cannot reproduce** after a common random sign flip?

The following reanalysis uses [public numerical records](https://github.com/ramkrip/qubitbellchsh/tree/9a9f0f62118006b32767882374d22331c58180e8) associated with [Pal, Karoliya, Sharma and Podila on preparation nonstationarity](https://arxiv.org/abs/2601.08290). They report repeated measurements on IBM Fez qubits 0 and 1 and Torino qubits 40 and 41. We ingest four datasets labelled QPU, separately for blocked and interleaved order. The [importer](../tools/ibm.py) checks the pinned bytes, device and qubit identifiers, setting order, angles, six repetitions of 1,024 shots per setting, all four outcome counts and agreement with the reported correlations. We do not adjust readout, discard trials or pool devices.

**Scope.** These are selected published qubit pairs and schedules. They do not rank the two processors. Each circuit controller is capable of seeing both questions. The paper investigates why a stationary source assumption is risky. Reuse of the products below defines four numerical instruments. Each is an explicit model with uniform marginals. A violation in that model does not certify a loophole-free Bell test or an asynchronous device. No new processor jobs ran.

## 1. A constructive classical test

For settings $00,01,10,11$, let $E$ be the vector of the four mean products of two signs. Flip one side's raw sign to match the anticorrelated convention of the source. Also multiply both signs by the same independent fair sign, guaranteeing uniform marginals without changing the products. In this model the entire distribution at a setting is $P(a,b)=(1+abE_{xy})/4$.

Form the four rows

$$ H=\begin{pmatrix}1&1&1&1\\1&1&-1&-1\\1&-1&1&-1\\1&-1&-1&1\end{pmatrix},\qquad t=HE/4. $$

A deterministic pair of local response tables gives one of the rows or its negative. Indeed the four product signs must multiply to +1. Each of these eight possibilities can be factored into two local sign tables. By orthogonality of the rows, the table is local exactly when $\sum_i|t_i|\le1$. Necessity follows by convexity. For sufficiency, select row $i$ with probability $|t_i|$ and incorporate its sign. Split any probability left over equally between a row and its negative. Flip both outputs by the same fair sign. The [saved record](../results/instruments.json) contains those lookup tables for both Torino instruments.

An instrument admitting such a simulation cannot help on **any** two-party task over the same information boundary that allows arbitrary classical shared randomness. This also covers repeated independent uses with local classical control. Simply substitute the shared-randomness simulator for each use. It does not cover other measurement choices on the underlying state, correlated repeated devices, or coherent quantum access to the equipment. Background includes [Werner and Wolf's full-correlation inequalities](https://arxiv.org/abs/quant-ph/0102024).

For a positive decision we also require an explicit physical realization of the products. A sufficient condition, verified on every supplied table, is $E_{0j}^2+E_{1j}^2\le1$ for each $j$. Use Z and X on the left of a Bell pair, and on the right a unit vector with those two components, completing the third component along Y. This construction realizes one common left measurement system. It makes no assertion about what happened inside the original instrument.

## 2. What the counts say

| Processor and ordering | Best four-setting score | 95% simultaneous range | Forecast projection |
|---|---:|---:|---:|
| Fez, interleaved | 81.6203% | 80.47–82.77% | 92.6481% |
| Fez, blocked | 81.1971% | 80.05–82.35% | 92.4788% |
| Torino, interleaved | 72.5220% | 71.37–73.67% | 89.0088% |
| Torino, blocked | 72.8475% | 71.70–74.00% | 89.1390% |

“Best” in column two means the maximum over the eight odd-sign tests, using the same four observed settings. It excludes the option of returning constants. The optimal local four-setting score is 75%. Each test scores agreements or disagreements on all 24,576 attempts in a schedule. For each fixed sign pattern the indicator of a win minus its conditional expectation is a bounded martingale difference. A one-sided Hoeffding bound has radius $\sqrt{\log(32/0.05)/(2\,24576)}$. There are four schedules and eight sign patterns. The opposite pattern reverses wins and losses, so this union bound covers both tails. Table endpoints are rounded outward. The ranges apply to conditional expected performance on the represented executions under complete, fixed-budget measurement and recording with no selection among hidden runs. They do not establish that the same rates apply in a new experiment. Our exact mixture statements apply to the point estimates.

For the [forecast mission](forecast.md), project the best four-setting score $q$ to $0.6+0.4q$, assuming perfect constant actions and no extra storage loss. The 90% local score wins against both Torino projections. The Fez projections exceed the local score and remain below the 93⅓% upper benchmark for one hypothetical fixed-time non-signalling resource. These are expectations under a reused model. The records include no such deadline task.

## 3. Transfer across schedules

Fix one level of local preprocessing. On each input choose one of two settings or a constant, then choose one of two output signs. These six options cover all deterministic binary decoders of a single use. Classical randomness cannot improve the expected optimum. Enumerate all left tables and choose the exact best of the six responses for each right input. [The independent checker](../verify_instruments.py) exhausts all 46,656 joint programs for the three-by-three [quiet channel](noise.md) example.

Fit using each interleaved table only. Keep those instructions and substitute that device's blocked table. This deterministic schedule split is a retrospective stress test. No data were collected for this task.

| Table | Fitted projection | Frozen program, blocked data | Classical |
|---|---:|---:|---:|
| Fez | 95.5315% | 95.4436% | 94.8052% |
| Torino | 94.8052% | 94.8052% | 94.8052% |

For the Fez program the projection equals $(60.5+16q)/77$ for its fixed sign test. Using the same simultaneous bound yields a lower value of 95.2053% on that blocked execution under the stated recording assumptions. A classical operator given the schedule could reproduce its aggregate counts by trial index.

The first compiler selects measurements on two signals and constants on the heavy route. The second can use constants everywhere. In the app open **Workshop → Processor counts** to change the world. The hardware tab can display the exact shared-coin simulation or export the empirical programs. The program supplied for a clock game, if any, must still obey the clock's stopping rules. The general matrix compiler assumes all private information is available at one local call.

## 4. Bring a table

One JSON input contains the counts of equal outcomes and total attempts at the four settings, in order 00, 01, 10, 11. The inversion flag negates one output sign globally. Include all attempts according to a fixed local fallback convention for losses. [Example table](../examples/instrument.json). Use the source root and run

~~~sh
python3 -m blackout instrument examples/instrument.json
python3 -m blackout instrument examples/instrument.json --world examples/quiet.json
python3 -B verify_instruments.py
~~~

The returned local controller entry is a pair of numbers. The first is a zero-based setting number or −1 for a constant. The second is the local sign multiplier or the constant itself. Counts are data. The tool cannot authenticate them. For a table violating the sufficient realization test and lacking an exact shared-coin decomposition, it reports a model-only result. See [data credits and provenance](../data/README.md) and the [physical protocol](hardware.md).
