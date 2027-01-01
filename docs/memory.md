# When is a qubit worth keeping?

A sender knows two bits. The receiver can retain one bit or one qubit. After the handoff, a new request asks for either original bit. How often does the learned quantum readout win? How far could anyone improve it by trying another detector?

The answer depends on how often each bit will be requested. Blackout learns two measurement circuits and gives two ranges of request frequencies. Inside the narrower range, the learned readout beats **every one-bit classical code**. Outside the wider range, Blackout can often supply a one-bit classical code that beats **any local binary measurement of this encoded qubit**, even one the experiment never tried. In between, it can abstain. You can change the request frequency after seeing the results.

~~~sh
blackout memory --out memory-lab
blackout verify memory-lab/balanced memory-lab/skewed
blackout access memory-lab/source.npz --from-study memory-lab --first .95 --out new-mix
~~~

The default CPU example locks two readouts after a 256-shot pilot and uses an untouched 768-shot validation block within the original 1,024 attempts. Use `--pilot 0` for ordinary simultaneous archive inference, `--phase 1.5` to hide part of the signal from X and Z, or `--budget 0` to prohibit any new acquisition. For a new `access` study use `--pilot N` only with an [untouched chronological suffix](replay.md).

The first command runs a deterministic CPU example by default. Different platforms can choose different numerical witnesses and therefore generate different simulated jobs. A custom seed, size or budget can leave the choice unresolved. In that case use `blackout verify memory-lab/balanced.json` or `skewed.json` for the unresolved part. The last command reuses the complete study. It may write a request if evidence is insufficient. The CLI never contacts an instrument.

## What a lab supplies

Wire 0 and wire 1 in the example are training labels. The other wires are **separate receivers**, each limited to one qubit. A single receiver works too. A shot contains label outcomes in Z and the outcome on each sensor in its chosen Pauli setting. The labels may be known classical bits recorded as two additional columns in the log. In that case the acquisition callback supplies those columns. Do not submit a circuit measuring fictitious label qubits. Bits in arrays are in increasing wire order. Binary histogram keys are in decreasing wire order.

~~~python
from blackout import Lab, Run, Shadows

log = Shadows.load("memory-lab/source.npz")
lab = Lab(log, max_rank=2, batch=2048, budget=8192, anytime=True)
run = Run.random_access(lab, labels=(0, 1), first=0.5)
model = run.inspect()
print(model.decide(), model.certified_window, model.possible_window)

ticket = run.ask()
if ticket:
    run.save("waiting.json")
    print(ticket.shots, ticket.basis)
~~~

Use `Run.load("waiting.json", log)` on restart. Supply a full histogram with `run.resume(ticket.reply(counts, job=job_id))` or use [interruptible jobs](stream.md). For automatic recovery with a token-idempotent instrument, run

~~~python
model = run.run(
    lambda batch: batch.collect(acquire, chunk=128, width=0.08, directory="jobs"),
    checkpoint="waiting.json",
)
~~~

Here `acquire` accepts one portion and returns its request token, job name and entire histogram using `portion.reply`. The token is a content digest. It does not authenticate a device. Export an established choice with `model.export("readout", first=0.5)`. A qubit choice writes two OpenQASM circuits. Each acts on the sensor wires alone, in `model.sensors` order, with no interaction between receivers. Send only the requested circuit to each fresh source copy. Reading the same qubit twice is outside this model. A classical choice writes the rule for `model.decide(first).code`. Call `code.encode(a, b)` at the sender and `code.decode(bit, query, coin=coin)` at the receiver. Supply an independent fair bit for an unspecified guess. Query 0 requests the first label.

For a refit on each completed prefix you can instead use `run.collect(acquire, chunk=128, checkpoint="waiting.json")`. The automatic callback must return each previously issued token idempotently. To retune a finished decoder offline while preserving selected decisions, use

~~~python
model = run.inspect()
refined = model.refine(run.lab, preserve=(.5, .03, .97))
for t in (.5, .03, .97):
    print(t, run.lab.verify(refined.dump(t))["decision"])
~~~

The refinement tries the normalized empirical correlation vectors, then a finite sequence of normalized interpolations back toward the original axes. It keeps the first candidate preserving every previously resolved choice at the supplied frequencies. It can improve the fitted score even after the lab knows what to deploy. It makes no promise of better held-out accuracy, and unlisted tasks must be checked again. See the [paired comparison](experiments.md#learn-two-readouts-then-change-the-task).

The learner uses a direction from the origin to the nearest point of the three correlation intervals considered as a box. When the origin is inside, it proposes an empirical direction instead. An unsupported direction can be tried in a proposal. Its final score still has to pass the evidence check. Use `model.retest(lab)` to check frozen angles, or `lab.random_access()` to fit anew. Each query is a separate measurement on the same ensemble. It is legitimate for the two rotations to be incompatible.

The next-measurement heuristic compares the weighted forecast shrinkage for the two accuracy intervals at the current cap. If neither contracts, or if the current angles are already ruled out against the classical alternative, it can probe poorly measured coordinates to inform the next fit. A probe forecast concerns that linear measurement alone. The resource choice may remain undecided. After every return both readouts and all label intervals are recomputed.

### How the pilot score changes the optimizer

With an earlier locked score, the default also tries to reuse a nonnegative multiple of its lower bound. Reverse the score if its negative has the stronger lower bound. After accounting for the locked terms, the residual for one sensor is proportional to $(u-c)\cdot v$, where $u$ is the new detector direction, $v$ its unknown three-component correlation in a box $B$ and $c$ a scaled locked direction. The code searches 33 multipliers with $\|c\|\le1$ on every sensor.

For fixed $c$, minimize $\|v\|-c\cdot v$ over $B$. At a nonzero solution the optimality condition is $v=\operatorname{clip}(t c,B)$ with $t=\|v\|$. Bracket the scalar fixed point between zero and two. The norm of the clipped vector is nonexpansive in $t$, so its difference from $t$ is nonincreasing. A nonzero solution gives $u=v/\|v\|$. The gradient condition shows this $v$ minimizes the residual for that $u$, and Cauchy-Schwarz gives the reverse inequality for every other detector. At a zero solution the software tries a feasible direction and scores it directly. This finite search proposes angles. The full comparison verifies the final choice independently of the optimization argument.

## What the comparison assumes

- The joint distribution of the two labels and the conditional states is fixed within the [declared source and error contract](lab.md#scope-and-data-contract). Conditional on the chosen mix, the realized request is drawn **after** encoding, independently of the source and every piece of information available beforehand, including public hints, side information, shared randomness and private coins. The sender can know its probability, never its realized value.
- The classical sender may redesign the encoding for each request probability. It can send one bit per receiver. Randomness shared with the receiver is independent of the labels. There is no shared entanglement in the classical alternative. No timing, ancillary channel, label leakage, access to another receiver or extra copy is allowed.
- The qubit statement concerns the particular source in the log. At prediction time each receiver gets one qubit and a query index. A decoder may be designed separately for each sensor. The objective is the weighted mean success across individual receivers. Combining their outcomes would be a different resource.
- The classical lower bound requires control over the sender to implement the corresponding code. If the physical source is immutable, this is a resource benchmark. It need not be a possible retrofit of the device.
- A qubit claim assumes the supplied model of the state, detector settings, control axes and information flow. The software cannot certify isolation, dimension, calibration or physical execution. A demonstration of quantum computation outperforming classical computation would require a different experiment.

## Exact classical limit with biased inputs

Write $A,B$ for the two label signs, with bit zero represented by $+1$. Let $t$ be the probability of requesting $A$. Define $a=|E[A]|$, $b=|E[B]|$ and $d=|E[AB]|$. The best success with one bit is

$$
 C(t)=1-\tfrac12\min\{t(1-a),(1-t)(1-b),\min(t,1-t)(1-d)\}.
$$

A deterministic decoder can output one of two reconstructed pairs, depending on the message. For each input the sender chooses the pair of smaller weighted Hamming distance. Two adjacent pairs fix one label and send the other exactly. The best fixed sign makes the first or second error term. Two opposite pairs fix the parity. An input of the wrong parity loses only on the less frequently requested label. This gives the third term. Duplicate pairs cannot improve the result. Independent shared coins form mixtures of deterministic strategies and cannot exceed the optimum. At equal query frequency and uniform labels the limit is 75%. When the labels coincide, a single bit can answer both perfectly.

The classical interval comes from the simultaneous bounds on the three label signs. For the lower guarantee, use a definite majority sign when one is certified, otherwise a fair coin. For the upper bound, allow the most favorable absolute value in each interval. These limits can be conservative when some corners of the three intervals are incompatible. The checker explicitly enumerates the relevant code families. The [tests](../tests/test_access.py) also enumerate every binary encoder and decoder.

## How evidence for one task limits the other

For a sensor with Pauli vector $\sigma=(X,Y,Z)$ write $u=E[A\sigma]$ and $v=E[B\sigma]$. A local projective measurement in direction $e$ predicts $A$ with probability $(1+e\cdot u)/2$. The comparison engine compiles the learned direction into one linear objective. In polar coordinates it emits `RZ(-azimuth)` followed by `RY(-polar)` before measuring Z. A missing Y measurement never implies a vanishing Y expectation.

The best binary measurement for $A$ has correlation $\max(a,\|u\|_2)$. Indeed a binary effect difference is $sI+e\cdot\sigma$ with $|s|+\|e\|_2\le1$. Maximize the linear payoff on that set. A constant guess or a projective detector attains the maximum. The same argument holds for $B$.

Each conditional qubit Bloch vector has norm at most one. Thus $\|u+v\|\le E|A+B|=1+E[AB]$ and $\|u-v\|\le1-E[AB]$. The parallelogram identity gives

$$\|u\|^2+\|v\|^2\le1+d^2.$$

Let $R_A,R_B$ be the best two correlations, including constant guesses. When a constant wins one component, the other cannot exceed one. Therefore $R_A^2+R_B^2\le1+\max(a,b,d)^2$. The same disk bound holds for the vector of weighted averages by convexity. A lower bound on the **achieved** correlation for $B$ now gives an upper bound on **every** measurement for $A$. Use zero if the lower bound is negative. Intersect this upper bound with the individual sensor norm bounds computed from direct X, Y and Z intervals. If a coordinate is missing, it retains its full range.

The disk bound prevents an unmeasured direction from being treated as free information. The checker also refuses incompatible lower bounds. It does not solve the full joint state completion problem. Compare the two linear interpolations of trained accuracy bounds with the classical bounds above. The strict intersections against all relevant one-bit code lines give `certified_window` and an outer `possible_window`. The latter can include unattainable weights. At an exact or numerically uncertain boundary use `decide(t)`. The cases $t=0$ and $t=1$ permit perfect classical transmission.

All decisions on these two tasks use the same simultaneous coverage event. That is why a new mix chosen after training needs no fresh experiment if the evidence already settles it. The independently checkable output records the measurement assumptions and arithmetic. It cannot establish that the acquisition log is authentic.

The problem is a two-to-one random access code. Relevant background includes [biased random access codes](https://arxiv.org/abs/2302.08494), [quantum bounds](https://arxiv.org/abs/2312.14142) and [quantum state discrimination by learned measurements](https://arxiv.org/abs/2111.13568). Blackout uses this setting to train, price and challenge a specific pair of readouts under partial information. No priority claim is attached to the underlying coding problem or the inequalities.
