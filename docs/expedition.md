# Two pairs across seven flights

The flight log opens **Night shift**. Each leg has one public weather state. Nova and Sol can agree on spending a pair before seeing the private cues for that leg. They cannot exchange cues or outcomes during the flight. Rewards are expected cargo units. A route with 85 cargo and a 75% success rate contributes 63.75. The displayed running score therefore separates the cost of a decision from the luck of one sampled flight.

There are five weather states, seven decisions and two initial pairs. A pair spent on leg 1 cannot be reused. Unused pairs retain 98.5% of their contrast per step. Fresh signal quality also varies with the sky. Performance is the one-round classical optimum or the physical witness at the current contrast. These are game parameters. They are not a calibration of a quantum memory.

Each next sky is sampled from a transition table conditional on the current public sky. The day’s UTC date seeds a reproducible first route. Both teams face the same skies even when their actions differ. The pilot controller uses only index, stock and current sky. It receives no date, random-generator state or future weather. Retrying a known deck gives a human more information, so individual scores are informal challenges.

The training environment supplies 128 departures per sky. The agent estimates transition probabilities from counts, then computes the value of holding versus spending by backward induction. It adds the expected value of tomorrow’s flight with the remaining stock to the current reward. Each decision uses only these tables. It is model-based planning on learned transitions. A separate planner can see the exact transition law for comparison.

| Public strategy | Expected cargo |
|---|---:|
| Never use a pair | 811.0676 |
| Spend on the first two opportunities with positive immediate gain | 829.5643 |
| Learned weather model | 839.5053 |
| Optimal policy for these two maneuvers under the true weather law | 839.5053 |

Holding on the first flight has higher continuation value, even though a pair could improve its immediate score. The comparison is restricted to these flight maneuvers and exogenous weather. It does not optimize joint multi-round quantum instruments, nor does it prove a sample bound. The learned controller happens to match the reference value at this seed. [The exhaustive test](../tests/test_expedition.py) checks all 15,625 possible weather continuations. [The source](../blackout/expedition.py) specifies the transition probabilities, and [the result](../results/expedition.json) contains the learned and reference policies.
