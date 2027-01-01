# Finding a cheaper way to confirm an update

Imagine a gain made up of two large correlations and a small correction. The large terms nearly cancel. Estimating all three to the precision of the correction can be expensive. There is another question worth asking. For each result the detector can actually return, how bad could the gain be after filling in all hidden signs in the least favorable way?

When the gain terms commute, the answer is another observable. Blackout constructs that observable, tests it on fresh copies and reuses every returned parity. If the result is inconclusive it can still use a [fixed test](power.md) of the full gain. You can run this on CPU with [the example](../examples/validation.py).

## One frozen proposal

~~~python
from blackout import Circuit, Lab, Update

lab = Lab(log, anytime=True, budget=1_000_000, batch=1_000_000)
proposal = Update.between(
    log.source, Circuit(3), Circuit(3).y(0).x(2),
    {"X0 X1": 0.25, "Z0 Z1": -0.25, "Y0 Y1 Z2": 0.005},
)
before = proposal.select(lab, anchors=()).comparison
test = lab.validation(before, gain=0.005, early=4096, chunk=64, miss=0.075)
after = test.run(acquire, checkpoint="validation.json")
status, evidence = test.decision()
print(status, lab.verify(evidence), lab.costs)
if status == "better":
    proposal.select(lab, anchors=()).export("approved")
~~~

Here `log` is the original archive, and `acquire` is your own token-idempotent callback. It accepts one job with `basis`, `shots`, `qasm()` and `token`, returning `job.reply(counts, job=unique_id, lost=lost_count)`. The code never discovers a backend. The large budget above illustrates a comparison with a small target. Set your own hard limits before requesting work. `test.ask()` gives the next request without running it. A one-basis request supports `stream`. A fixed randomized trial exposes its assigned `jobs`. Pass a complete receipt to `test.resume`. To resume the automatic workflow, use

~~~python
from blackout import Validation

test = Validation.load("validation.json", log)
after = test.run(acquire, checkpoint="validation.json")
for document in test.proofs:
    print(test.lab.verify(document))
~~~

Keep the adjacent `.jobs` directory. Reconcile an interrupted submission with the instrument using its token before retrying. A checkpoint saves the chosen directions and allocation. An automatic run never submits a second job to replace outcomes it did not like.

The proposal stays frozen. `inspect()` returns its comparison. `decision()` returns the actual reason to stop. `better` means the gain has a lower bound above the original margin. `below_target` means the upper bound is below the margin plus the specified gain. A small beneficial improvement can satisfy both criteria. The original positive comparison takes precedence. The returns `unresolved`, `unchecked` and `conflict` authorize no change. For another task or a refit, continue on `test.lab`. The deployable circuit must still pass its own comparison.

## Spending policy

The controller first prices the direct decision. When a supported commuting algebra offers a promising lower bound, it compares the two directions. The second direction tests whether the update falls below the requested target. The planner uses the expected growth under a pilot forecast to choose the direction and skip an uneconomical first stage. This is an estimate. If a full test is initially affordable, it reserves enough budget for a conservative unpruned fallback after a screen. The actual second round is priced again using the new data. If the budget was too small in the first place, a short test can still be useful, with no guarantee of a funded fallback. A laboratory can bypass early testing with `early=0`.

The original lab's simultaneous failure budget covers the positive and below-target decisions. `miss` sets the conditional miss allowance of the terminal fixed test. Earlier stopping, erasures, unsupported measurements, inability to afford a priced test and numerical abstention affect the overall probability of approval. The full workflow has no blanket promise of the same miss rate. No validated update can be inferred from an expected shot count or a promising pilot alone.

## From commuting signs to an observable

Write the ideal gain as $g(s)=c+\sum h_j s_j$ on simultaneous eigenspaces indexed by $s$. The signs obey Pauli multiplication including phases. For example, $XX\,ZZ=-YY$. Include the margin $m$ and approximation error $e$. The exact observable being studied may differ from $g$ by at most $e$ in expectation. One product setting reveals signs $x$ from the closed group. Compute

$$
D(x)=\min_{s\ {\rm extending}\ x} g(s)-m-e .
$$

The minima give a pointwise sharp lower bound for the nominal excess minus the allowance. Any larger value at a particular $x$ violates the bound on an eigenstate attaining its minimum. This argument applies to a commuting group. Simply inspecting the diagonal of a noncommuting Hamiltonian can give a false bound. `Lab.envelope` requires one closed Abelian group, at most ten independent generators. The automatic workflow skips the shortcut otherwise.

A Walsh transform writes $D$ as a constant plus a score $Q$ on compatible Pauli signs. The implementation rechecks both spectral endpoints of $g-Q$ and pads outwards for roundoff. The independent checker generates all signed characters by Pauli multiplication. It checks operator domination at every character, including phase constraints, and requires the lower bound to be tight within its stated numerical tolerance for each visible pattern. A general quantum state can have coherence in this basis. The operator inequality holds on every state.

## Betting on one detector setting

Let the implemented lower bound be $d+Q$ with $Q$ in $[a,b]$. A nonpositive gain above the margin implies that the observed conditional mean of $X=(Q-a)/(b-a)$ is at most

$$p=-(d+a)/(b-a)+v,$$

where $v$ bounds total variation error for the full measurement. For a precommitted fraction $0<f\le1$, each factor $1-f+fX/p$ is nonnegative and has conditional expectation at most one under the null. Charge a completely lost outcome as $X=0$. A product above $1/\delta$ therefore rejects safely under optional stopping. Invert at the recorded prefix to get a reusable one-sided bound. This experiment pays its entire directional allowance on one tail. It makes no two-sided terminal width promise.

To select the stake, estimate the probabilities of the possible scores using the pilot. Favor rows where all required signs were observable together. Without such rows use separately estimated moments with a clipped, renormalized inverse Walsh transform. This fallback is only a prediction. Optimize expected log wealth over $f$ by bisection. The search stays just inside the all-in endpoint. The choice of stake and basis is completed before any returns. A bad working model can waste shots or leave the result open. It cannot turn a prediction into a paid observation.

For one fixed setting assume an exact forecast $P$ on the revealed parity signs, zero allowance for noise and approximation, and both positive and negative attainable values of $D$. With only the commuting objective specified, all visible laws $R$ satisfying $E_R D\le0$ are possible under the null. Mix the minimizing eigenstates to realize each law. For any nonnegative factor $F$ valid on this null set, Jensen's inequality gives $E_P\log F\le\inf_R \mathrm{KL}(P\,\Vert\,R)$. Maximizing $E_P\log(1+\lambda D)$ over the nonnegative feasible multipliers attains this bound. At an interior maximum set $R(x)=P(x)/(1+\lambda D(x))$. The vanishing derivative makes $E_R D=0$ and normalizes $R$. At the positive boundary, assign any leftover mass to a minimizing outcome where the denominator vanishes. When $P$ itself is in the null use $F=1$. This result describes the ideal criterion. It does not imply that finite pilot estimates choose the globally best strategy.

## A family with a large difference between fixed and typical cost

Take $A=XXI$, $B=ZZI$, $C=YYZ$ and $G=(A-B)/2+\eta C$ for $0<\eta<1/2$. The two-qubit signs commute, but no product Pauli measurement sees two of these three words. This is exactly the gain of the Pauli update in the example for $\eta=0.01$. On the XXZ setting let $a$ be the outcome for $A$ and $z$ the last sign. Since $C=-ABZ_2$, minimizing over $B$ gives

$$D(a,z)=(a-1)/2-\eta a z.$$

The score includes an **XXZ term absent from the objective**. On an aligned source with $A=B=+1$ and $E[C]=1/2$, the true gain is $g=\eta/2$. The lower bound has no residual slack. The test depends on rare errors of $A$ and a well-resolved sign of the last wire. If the source produces defects the bound can have negative mean even while the update is useful. This motivates the fallback and the adverse cases in the [protocol](../benchmarks/decision_protocol.md).

Three cost calculations help distinguish what is achievable.

1. **Uniform hard cap.** With no prior information and ideal detectors, a fresh randomized test reduces to coins of probabilities $1/2$ and $1/2+g/[2(1+\eta)]$. A hard pair of states has equal signed polarization on the three words. Its absolute coefficient sum is at most $3g/(1+\eta)\le1$. The [coin comparison](power.md) applies, so the minimax hard cap scales as $\Theta(1/\eta^2)$ at fixed nontrivial risks. A direct fixed test with an achievable lattice cutoff can be certified exactly, including the exclusion of the preceding cap.
2. **Expected cost on the aligned state.** Let $d=g/(1+\eta+g)$. Replace each copy of the aligned state independently by a joint minimum eigenstate with probability $d$. The mixture has gain zero. For any procedure accepting the aligned state with probability $p\ge1-\beta$, an accepting transcript of length $N$ occurs under the mixture with at least $(1-d)^N$ times its aligned probability. This follows by considering only the branch with no replacements before stopping. Jensen gives
   $$E_+N\ \ge\ \frac{(1-\beta)\log((1-\beta)/\delta)}{-\log(1-d)}.$$
   Here $\delta$ bounds false approval on all null states. This lower bound is of order $1/\eta$. Charge the pilot as well if the decision depends on it.
3. **Attainable order.** In the ideal XXZ experiment take $F=1+D/(1+\eta)$. On the aligned source the increments of log wealth have mean $r=\tfrac34\log((1+2\eta)/(1+\eta))+\tfrac14\log(1/(1+\eta))$, which is $\eta/2+O(\eta^2)$. At a threshold $1/\delta$ the mean stopping time is at most $(\log(1/\delta)+\log((1+2\eta)/(1+\eta)))/r$ by the bounded overshoot and Wald's identity. To retain a uniform power guarantee in the idealized protocol, reserve half the false-approval level for this first test, truncate at $K/\eta$ attempts for a sufficiently large constant $K$, and otherwise run an independent full test with the remaining level. The aligned probability of reaching that fallback is exponentially small in $1/\eta$ by Hoeffding's inequality on the bounded log increments. Its $O(1/\eta^2)$ cost therefore preserves the $O(1/\eta)$ expected cost on the aligned state. The unconditional risks follow by a union bound and the independent fallback. This argument uses a known setting and no erasures. The automatic pilot-based implementation can select a different setting or skip the first stage entirely.

A large ratio between a favorable run and the uniform hard cap is compatible with very little difference between two well-designed sequential methods. Compare to both before assigning economic value.
