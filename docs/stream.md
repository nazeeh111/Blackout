# Collect a measurement in interruptible jobs

A device may be able to deliver 64 counts now and another 64 later. With `anytime=True`, Blackout can stop after any complete prefix of one requested measurement. The score is fixed before seeing the first outcome. The terminal size is a cap. Calibration is charged once per batch under a single validity window.

~~~python
from blackout import Lab

lab = Lab.empty(12, source="variance-example", batch=1024, budget=2048,
                anytime=True, provenance="simulation", calibration_shots=7)
change = {f"Z{i}": 1/12 for i in range(12)}
change["I"] = 0.03
ticket = lab.ask(lab.compare(change))

def instrument(part):
    # Two possible strings, each with exactly six set bits.
    return part.reply({"01"*6: 32, "10"*6: 32}, job=part.token)

receipt = ticket.collect(instrument, chunk=64, directory="jobs")
answer = lab.resume(receipt)
print(answer.status, lab.costs)
~~~

The device in this deliberately simple example always returns the same **average** sign, zero. Every individual column still fluctuates. In a control using `"0"*12` and `"1"*12` in equal numbers, the individual columns have the same means and the average sign jumps between ±1. Early stopping can tell these cases apart.

For a training recipe, use the same callback with `run.run(lambda batch: batch.collect(instrument, chunk=64, directory="jobs"), checkpoint="run.json")`. A real instrument must handle a final portion smaller than the nominal chunk size. Pass `width=...` to `collect` to request a precision stop instead of a decision stop. This is a stopping signal on the frozen proposal. The final physical comparison and any refit are separate.

## Operating contract

- Pass a **token-idempotent** backend. Look up the token in your instrument's job ledger before submitting anything. Resolve an ambiguous timeout with that ledger. A file cannot prove that a remote instrument did or did not run a job.
- For manual control, call `stream = ticket.stream(chunk=64)`, then `part = stream.ask()`. Apply `part.circuit()` after preparing the matching source. Pass `part.reply(counts, job=job, lost=lost)` to `stream.resume`. Inspect `stream.progress`. Count every attempt. `stream.finish()` gives the receipt for `lab.resume` even when stopped manually. Consume every outstanding job first.
- `part.token` binds the parent request, starting position and size. Use distinct job names. Keep one writer per study. Save `stream.save(path)` and use `Stream.load(path, ticket)` from `blackout.stream` on restart. The `directory` option above keeps a small cursor and a sibling `.parts` folder with one immutable receipt per job. Keep both on the same filesystem. On restart the reader checks the chain in order and recovers a final receipt written just before a cursor update. A manual `stream.save` snapshot stays self-contained. The parent lab records completed receipts. Until a receipt is transferred to the lab, in-flight costs belong to the stream.
- Use complete portions in acquisition order. Count losses even if the detector dropped the entire job. No removal of disagreeable outcomes, sorting a finished histogram to manufacture a prefix, changing the basis during the stream, or spending a stopped token on another experiment. If the calibration cannot span all portions, arrange a different contract.
- A normal `Batch.reply` still requires the full scheduled size. A sequential prefix requires a stream receipt. Fixed-size studies from the original trainer retain the original confidence allocation.
- A saved comparison can contain a histogram of the **signs in the committed score**. Those signs may determine detector bits. Treat proofs, checkpoints, and instrument receipts as sensitive lab data. Review before sharing. The independent checker tests internal arithmetic and consistency. It cannot authenticate a job or its order.

## Why optional stopping is covered

The [same source, noise and confidence assumptions](lab.md#scope-and-data-contract) apply. At logical batch $j$, the scalar score has failure budget $\delta=\alpha/[2j(j+1)]$. For the sequential option, allocate half to the terminal Chernoff interval at the scheduled maximum and half to two time-uniform tails. Consequently the terminal width forecast uses $\delta/2$ in place of $\delta$. Minimum claims concern this terminal envelope. A prefix may settle a decision much earlier.

Rescale the score using its actual attainable range to $X\in[0,1]$. Under a null in which the conditional mean of every next observation is at most $p>0$, the process

$$
 M_t(p)=\sum_f w_f\prod_{i=1}^t (1-f+f X_i/p)
$$

starts at one and is a nonnegative supermartingale. Each fixed-fraction account has a nonnegative multiplier with conditional mean at most one. Its fixed-weight mixture inherits that property. Blackout puts weights $1/4$ on each of $f=1$ and $0.9$, and $1/32$ on each $2^{-k}$ for $k=1,\ldots,16$. By Ville's inequality, the probability of ever crossing $4/\delta$ is at most $\delta/4$ under the null. The process is decreasing in $p$. Invert this monotone test for a lower bound and repeat on $1-X$ for the upper bound. The policy may choose when to inspect the prefix. No assumption of independence among wires appears.

A lost shot contributes zero to each of the two separate one-sided statistics. Under a conditional total variation error bound $\eta$, the detector mean of a unit-range score can differ from the source mean by at most $\eta$. Subtract this allowance from each one-sided lower cutoff. At the cap also intersect with the fixed-terminal interval. Never apply that extra interval to a shorter prefix.

The implementation accumulates sign counts as portions arrive. Repeated one-setting scores only revisit distinct sign patterns. The joint measurement has four cells regardless of history length. A custom `stop` callback that requests every raw prefix, or a full refit on each one, can still have quadratic total cost. Increase the chunk size to reduce that work. Keep the final lab document and any individual files within the 64 MB JSON reader limit.

The factors commute, so a histogram is sufficient to evaluate this process on a genuine prefix. The [implementation](../src/blackout/_betting.py) calculates exact dyadic totals before numerical log-wealth evaluation. The independent checker re-evaluates the asserted cutoffs directly. It also checks that the sign patterns project to the recorded parity increments, including dependent products within a visible group.

For an exactly constant normalized score $x$ with no loss, the all-in account alone implies a lower cutoff of at least $x(\delta/16)^{1/t}$ in exact arithmetic. The complementary account yields the other side. The resulting normalized width is at most $1-(\delta/16)^{1/t}$ before noise inflation. It decays as $1/t$ in this special case. Highly variable data can erase that benefit, and splitting the terminal confidence payment has a cost.

Betting-based confidence sequences are established methods. See [Waudby-Smith and Ramdas](https://arxiv.org/abs/2010.09686) and [early stopping for quantum properties](https://arxiv.org/abs/2612.06471). Blackout combines an order-insensitive mixture on a planned comparison score with a separately paid terminal guarantee, reuse of the raw outcomes for other tasks, resumable acquisition and independent numerical checks.
