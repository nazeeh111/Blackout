# Where the method fits

The practical problem is deciding whether a **specific alternative** can replace the current model after the original source is unavailable. The decision can require fewer observables than predicting both losses accurately. Local measurements can also restrict unmeasured observables through positivity. When that still leaves a choice ambiguous, a lab needs a measurement it can actually perform and a reason to prioritize it.

## Related approaches and remaining questions

| Approach | Relationship to Blackout |
|---|---|
| [Classical shadows](https://arxiv.org/abs/2002.08953) and [adaptive prediction](https://arxiv.org/abs/2410.15501) | Reuse many observations and account for what changes when a query depends on earlier answers. Blackout pays explicitly for a countable Pauli family, including word weight and register width. It makes no dimension-free promise for arbitrary adaptive queries. |
| [Incoherent dynamics learning](https://arxiv.org/abs/2303.12834) | Learn from separate input and output information. The circuit family and two-probe use case follow the experimental setting. The local product identities and full-string tree contractions use additional graph structure. |
| [Predictive surrogates](https://arxiv.org/abs/2507.17470) | A surrogate can reuse costly evaluations across parameters. A small prediction error on average does not itself bound a particular change selected by optimizing the surrogate. Blackout restricts the model and carries a comparison interval. |
| [Quantum backpropagation and information reuse](https://arxiv.org/abs/2305.13362) | Repeated access to classical intermediate values is a strong assumption for quantum circuits. Blackout differentiates a classical compiled map of stored measurements. It offers no general quantum reverse-mode primitive. |
| [QUIVER and directional gradients](https://arxiv.org/abs/2606.09734) | Directional gradient estimates address the cost of querying parameterized hardware. Our use case has a fixed source and a postprocessing circuit with a supported local expansion. A forward-gradient method remains relevant when that expansion fails. |
| [Adaptive estimation of observables](https://arxiv.org/abs/2110.15339), [variance reduction](https://arxiv.org/abs/2603.20029) and [fast Pauli measurement design](https://arxiv.org/abs/2612.11980) | Efficient grouping and variance-aware allocation are strong alternatives for known Hamiltonians. Our proposal prices the uncertainty in a particular **difference**, incorporating the archive and an explicit common-score criterion. |
| [Constraint-enhanced learning](https://arxiv.org/abs/2609.39935) and [Pauli setting coverage](https://arxiv.org/abs/2611.23827) | Other work already turns quantum constraints and shared outcomes into information about additional observables. The library applies a closed algebra to a proposed circuit change and simultaneously optimizes one precommitted scalar readout on a permitted setting. |
| [Minimax fidelity estimation](https://arxiv.org/abs/2112.07925) | Pairs of hard-to-distinguish states connect to statistical limits for prescribed protocols. Blackout uses an explicit total-variation dual for a particular width envelope. Its lower bound should not be interpreted as a statistical lower bound for every estimator. |
| [Locally entangled classical shadows](https://arxiv.org/abs/2305.10723) | Joint readouts can improve some estimates. Blackout compares product and joint performance for a specified contrast and an admissible interval for the unmeasured YY correlation. |

## What can be tested independently

1. The algebra and [single-batch dual](lab.md) give a useful test for whether a more expensive experiment is required. Recover a pair of compatible state completions for every admissible basis, or exhibit an attainable upper witness that rules out an earlier high cost estimate. The decision should survive an independent verifier and arbitrary changes of task.
2. The [planar minimax calculation](design.md) gives explicit primal measurements and a dual value. The unknown-YY no-improvement statement can be challenged by changing the state family, permitting bias or changing the detector law. Those are different mathematical problems.
3. The [dynamics kernel](dynamics.md) can be falsified by comparing exact small graphs with the Pauli compiler, then measuring failure as the physical process moves away from the single-layer family. A likelihood model that includes the wrong detector channel can be confidently wrong.

The synthesis and numerical tests here are a software contribution. Priority for a new theorem has not been established. The experiments do not establish a universal copy advantage over the literature, a violation of a classical computational lower bound or a quantum speedup.

## A prospective experiment worth running

Fix a device and pair or small register, control menu, task family and independent calibration rule before collecting results. Randomize the order of interleaved history, requested and comparison batches. Reserve a separate audit sequence, include every failed submission and compare the identical predeclared target with reusing a fixed tomographic sketch. Log the actual queue time, QPU time and calibration attempts. Use a new validity window after an undeclared jump. In a second study compare parity-only returns with full histograms from the same controls. A conclusion about costs on hardware must wait for those records.
