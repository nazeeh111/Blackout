# What the kernel checks

Run `make formal` with Lean 4.36.0 installed. The proof imports only Lean's standard library. The shell script compiles the two modules with warnings treated as errors, then checks a separate [acceptance file](Accept.lean) against their exported theorems. It fails on unrecognized axiom dependencies. [The recorded output](acceptance.txt) is for the named compiler version. Lean's standard propositional extensionality, quotient soundness and classical choice are allowed. No additional axiom, admission or native evaluation result is needed.

## Wiring

The first target is the cancellation step in [the fixed-link construction](../docs/wiring.md). Take any two nonnegative call indices in a downward-closed array. A cell to the right of or below an absent cell is absent too. Each pilot can remember earlier bits. All indices start at zero.

[Wiring.lean](Wiring.lean) proves that every assignment of occupied outputs satisfying the stated cell law gives parity equal to the product of the two bits on a covered call and zero otherwise. It constructs a compatible second wing for every first-wing coin assignment, ruling out vacuity. A concrete example shows how the identity can fail for an array with a hole. The four-setting deterministic obstruction and the arithmetic placing the 16-beat threshold between 99 and 100 are checked too. This proves algebraic facts about the hypothetical devices. The no-signalling and independence arguments, the budget-to-shape construction and the physical comparison are separate.

## Fresh quantum supply

[Variance.lean](Variance.lean) checks scalar inequalities from [the memory theorem](../docs/memory.md) in an arbitrary linearly ordered commutative ring. Positive square roots are specified by equations and signs, so no analytic library is needed.

- In the acceptance theorem `spin_bound`, $t$ is squared concurrence, $p,d$ are the two squared transverse components and $z,g$ the products of the axial and transverse lengths. After flipping the two directions to the same hemisphere the inner product is at least $z-g$. $a,b$ are the cosine and sine of their half-angle. The conclusion bounds $a A+b B-1$ by $(\sqrt2-1)q$, where $A,B$ are the correlation lengths in the sum and difference directions and $q$ is the geometric mean of the two variances. The hypotheses include $A^2+B^2\le1+t$, $A\le1$ and $B\ge\sqrt t$. The proof checks the half-angle step, both scalar cases and the square root comparisons by ordered polynomial identities.
- `scaled_bound` handles the passage from spin reflections to the two contraction weights, conditional on the convex decomposition in the note.
- `timing_average` checks the weighted sum over any finite list of nonnegative probability weights. It assumes the individual excesses satisfy their respective variance bounds and the total variance budget is at most one.

**Remaining mathematical arguments.** The finite-dimensional Hilbert-space reductions, the interpretation of the scalar hypotheses, the conditional compression, the orthogonal projection budget, and the probabilistic test are written proofs. No mechanized verification of those steps or of any device is claimed. The [numerical replay](../verify_memory.py) separately exercises 20,000 biased qubit examples and all 61,696 prefixes in the 16-beat wiring sweep. The test suite includes adversarial changes to a timing ledger and an impossible combination of two separately plausible fits.
