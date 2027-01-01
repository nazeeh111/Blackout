# Two questions to ask before installing a new detector

## Can postprocessing match the best guaranteed rotation?

Use `Lab.align` with an energy made of compatible, independent Pauli signs. A path of ZZ correlations is one example.

~~~python
from blackout import Lab, Shadows
from blackout.verify import check

log = Shadows.from_qiskit(
    [{"0101": 1024, "1010": 1024}], [[2]*4],
    source="alignment", run="one", provenance="simulation",
)
lab = Lab(log)
fit = lab.align({"Z0 Z1": -1, "Z1 Z2": -1, "Z2 Z3": -1})
print(fit.mask, fit.decode("0101"), check(fit.dump()))
choice = fit.select(lab)
~~~

`decode` applies a fixed, reversible XOR mask to a reading in the specified basis. Bit strings have the highest wire first. If the physical state must be changed, the proposal contains an equivalent layer of Pauli pulses. Only use it after a successful `select`. With `empirical=True` the fitter proposes flips from the observed signs instead. The selection still uses the full comparison engine.

Suppose the energy is $\sum_j c_j P_j$. Every wire must have one common Pauli axis across terms. Take the intersection of the simultaneous intervals for each requested sign $\mu_j=E[P_j]$. Consider only this box of information. Assume the binary support rows of the words are linearly independent. Then the largest guaranteed energy decrease over arbitrary products of single-qubit rotations or their mixtures is

$$ 2\sum_j \max(0,\min_{\mu_j} c_j\mu_j). $$

To see the upper bound, choose all minimizing endpoints. There is a diagonal state in the common product basis attaining them jointly. Draw each requested sign independently with that mean and solve the full-row-rank binary equations for a realizing bit string. On this state any product rotation multiplies each expectation by a product of local axis projections in $[-1,1]$. This proves the termwise upper bound. To attain it for all states in the box, reverse exactly the signs with strictly positive minimum. A second binary elimination produces a single wire mask. The [checker](../src/blackout/audit.py) tests independence, compatibility, the interval computation, requested signs and corresponding gates.

The result is exact for this restricted information model. Other observables, coupled confidence constraints, nonlocal unitaries or irreversible resets can change the answer. The separate `select` check may exploit more of the actual archive.

## Can a learned measurement beat every choice from an existing menu?

A label wire is measured in Z. Each sensor must predict that hidden sign from a single local reading. The available reference menu consists of X and Z followed by **any** binary postprocessing. A sensor may always guess either constant. Strategies may choose different rules on different sensors, with shared independent randomness but no communication or access to the label. The objective is average correct predictions, with optional positive sensor weights.

~~~python
fit = lab.receiver(reference=0, sensors=[1, 2, 3])
print(fit.accepted, fit.competitors, fit.comparison.lower)
~~~

The example above has Z data only. Unknown X correlations can prevent a decision. In a new study with a budget, `Run.receiver` can request a measurement and fit again. For a manual frozen comparison, call `lab.ask(fit.comparison)`, then `lab.resume(reply)` and `fit.refresh(lab)`. The receiver's proposal contains one Y rotation per sensor. Its deployment circuit omits the label wire. Export requires an established improvement. The comparator is a detector menu, so this is different from the [one-bit communication benchmark](memory.md).

### A single bound for all rivals

Let $R$ be the reference sign. For sensor $i$ put $x=E[RX_i]$, $z=E[RZ_i]$ and $d=|E[R]|$. The six distinct strategies per sensor are each measured sign, its reversal, and the two constants. The best competitor has correlation $\max(|x|,|z|,d)$. Randomizing cannot improve a maximum. The sensor's proposed direction at angle $\theta$ has correlation $x\sin\theta+z\cos\theta$. Its excess correlation is

$$ g_\theta(x,z,d)=x\sin\theta+z\cos\theta-\max(|x|,|z|,d). $$

Multiply by half the sensor's normalized weight to obtain its contribution to the success difference. The formula simultaneously compares against $6^m$ deterministic choices on $m$ sensors, even if the best choice is selected in hindsight with knowledge of the true state.

Use the simultaneous intervals for $x,z$ and the reference bias. For fixed angle the minimum is at a corner of the rectangle and the largest possible $d$, by concavity and monotonicity. The best worst-case angle is at a stationary point of an active corner sinusoid or an intersection of two such curves. The learner checks those cases analytically. `training_floor` and `best_floor` refer to this **rectangular** uncertainty model. Some corners may be unphysical. Additional constraints can improve the decision. The model does not assign a probability to the choice of state.

### Carry the nonlinear comparison into the next experiment

To price measuring coordinate $t$ equal to $x$ or $z$, approximate $g$ by an affine expression with slope $q$ on that coordinate. Bound the residual $g-qt$ across the rectangle and bias interval. The lower endpoint uses the corners as before. The upper endpoint uses the smallest bias and the vertices where one of the five competing affine functions is maximal. Blackout minimizes the residual width plus $2\kappa |q|$ for each coordinate. The minimum of this convex piecewise-linear function occurs at zero or a crossing of the bounding lines. The planner uses the cheaper coordinate, or respects a supplied list of allowed whole settings. This is an envelope for additive scores. It does not assert that arbitrary nonlinear experiments are exhausted.

Sum the weighted residual intervals and represent the result by midpoint plus a symmetric error allowance. The [general lab](lab.md) can now plan, measure and update one affine contrast. Each selected score is still committed in advance. The verifier reconstructs the boxes at the frozen prefix, checks the angular floor, independently intersects the five polygons and checks that the affine envelope covers the nonlinear gain. A decision requires the resulting **lower** endpoint to exceed the requested margin. When an acquisition can only probe an uncertain axis, evaluate the fitted receiver again before drawing a conclusion.
