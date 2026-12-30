# Experimental questions

## Cross-basis policy transfer on stored hardware data

This is an exploratory retrospective protocol. The file structure, one example row per file and the previously studied rotated-control schedules were visible before choosing the split. Keep the split fixed across all pairs. Include all four equal-axis Bell-state archives in the pinned Pal repository. They identify sixteen source sessions on two IBM processors. Repeated physical pairs and shared devices preclude treating these as independent processors.

The first task recorded one 2,048-shot batch of ZZ and one of YY per source, repeat 0. Start the new task without any X readout or any target-state label as an input feature. Train local CHSH controllers in the XZ plane. Charge all earlier measurements. If evidence cannot establish a gain over 75%, use a balanced spin candidate with Z sign learned from ZZ and X sign given by the opposite product of the ZZ and YY signs. Ask for at most one additional 2,048-shot batch among XX, YY and ZZ. Only use a matching archived batch. For XX use repeat 0, for the others repeat 1. Refit after return. Always fall back to the exact classical policy if approval fails.

Compare the reuse protocol with these alternatives.

- Relearn from the two direct controls XX (repeat 0) and ZZ (repeat 1) after discarding the earlier measurements.
- Keep the earlier data and collect only the missing XX (repeat 0).
- Use no new copy and take the best classical actions.

For each policy compute the projected score from disjoint ZZ and XX repeats 2–4. Unseen cross terms receive a worst-case allowance. Score differences use the same held-out counts and the difference of policy coefficients. Record approvals, audit failures, physical attempts available and attempts selected by each replay. Held-out shots count toward audited totals, once per comparison. No backend was contacted. A hypothetical acquisition order on pre-existing records cannot demonstrate prospective savings.

Allocate a family error of 0.05 across the sixteen source sessions, three quantum pipelines and the held-out checks by union bounds. Report both the zero-systematic case and sensitivity to a two percent additive parity bias. Do not re-tune on the reserved counts. Treat every interval as conditional on the declared axes, same-source conditional means and missing-count model. No assertion of stationarity follows from an archive.

## Decoder transfer

An earlier exploratory run fitted a right-wire rotation using only round-robin Fez and Torino control records. Project onto the separate blocked schedule. Compare with both the identity in the native analyser frame and the ideal frame correction. Distinguish a gain against an uncorrected analyser from a gain against the analytic alignment. The alignment angle is known to the benchmark, never a hidden target variable. Include end-to-end shot costs, historical labels and unknown calibration overhead.

## Independent synthetic trials

Use independent seeds and separately report a no-reuse retraining baseline, shared measurement reuse, a classical alternative, a method-specific ablation and the cost of auditing. Equal performance requires direct assessment on the same held-out tasks. A method that abstains on every task cannot claim savings on a target it never reached. Report all failures, means and paired differences. Keep finite-source numerical experiments separate from hardware replay.
