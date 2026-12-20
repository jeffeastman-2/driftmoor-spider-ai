# dJEPA-1B — Does longer-range prediction help a Driftmoor spider?

**The 25-turn hybrid established 11 of 30 populations.** The one-turn hybrid established four using all available starts, or five when restricted to the exact starting moments eligible for 25-turn prediction. Predictive-only encoders produced zero egg sacs at every horizon. Keep v4 and RL-1 as external references.

## Experiment

For each spider, predict the target GRU state at t+h directly from the online state and executed motor command at t. The predictor sees no subsequent observations or future actions. The target encoder processes the recorded history up to t+h with moving-average weights and stopped gradients. Intermediate actions come from the demonstration policy. This is a representation-learning experiment. No predictor plans during play.

All fits use [dJEPA-1](../djepa1/README.md) histories, action feedback, input masking, 20 epochs, initialization seeds 83/137/251 and 64-dimensional recurrent state. Hybrid adds teacher goal loss on all valid frames. The linear probes are trained after freezing representations. They use identical goal labels and a fixed ten-turn feeding and death window, including for predictive-only encoders. No new interventions or teacher corrections. No horizon selection on validation. Comparing these exploratory results on reused seeds calls for new holdouts.

## All available starts

| Encoder | Turns | Goal macro F1 | Death AP | Feeding AP | Established | Eggs | Total living |
|---|---:|---:|---:|---:|---:|---:|---:|
| Predictive | 1 | .513 | .155 | .768 | 0/30 | 0 | 0 |
| Predictive | 5 | .517 | .192 | .783 | 0/30 | 0 | 0 |
| Predictive | 10 | .529 | .186 | .771 | 0/30 | 0 | 0 |
| Predictive | 25 | .489 | .080 | .730 | 0/30 | 0 | 3 |
| Hybrid | 1 | .840 | .767 | .823 | 4/30 | 93 | 164 |
| Hybrid | 5 | .836 | .734 | .828 | 6/30 | 163 | 266 |
| Hybrid | 10 | .832 | .772 | .822 | 9/30 | 207 | 312 |
| Hybrid | 25 | .838 | .772 | .824 | 11/30 | 239 | 375 |

AP means average precision. Probe scores average three fits over 41,024 held-out decisions, excluding incomplete event windows for the event probes. Each fit drives ten 500-turn caverns (32101–32110) with frozen linear goal selection and original pursuit. Established means more than two alive at turn 500. The 30 trials per cell share ten environments. The 25-turn hybrid gained ten establishment outcomes and lost three versus one turn. Counts by initialization changed from 1/3/0 to 5/2/4. The earlier imitation-only reference gave 7/30. Cross-run variation is substantial.

## Selection effect

Longer horizons exclude near-death and late-recording frames from prediction. At 1/5/10/25 turns, 34,149 / 32,657 / 30,857 / 25,855 training pairs remain. Of 489 observable starts with death within ten rounds, 441 / 247 / 0 / 0 remain. No fabricated terminal state is used. A matched comparison holds prediction starts constant at the 25,855 with a 25-turn successor. Hybrid establishment then runs 5/7/4/11. The 25-turn arm gains eight and loses two versus the matched one-turn arm. The improvement at 25 survives this check, while a steady increase does not. The 25-turn results are shared between both comparisons, yielding 42 distinct fits and 420 live runs. Missing future states and intervening teacher actions limit causal conclusions.

![Horizon comparison](results/horizons.png)

## Reproduce

Run from the spider AI root with the environment described in dJEPA-1. Ultra used Driftmoor 8d67b9a. DJEPA_OUT should point to the dJEPA-1 directory containing dataset.pt, or run the original collect and fit commands first. DJEPA1B_OUT should be fresh. A rerun skips finished fits and trials in that folder. Keep the same versions and settings when resuming.

```sh
export DRIFTMOOR_ROOT="$HOME/Python/Driftmoor"
export DJEPA_OUT="$PWD/experiments/djepa1/runs"
export DJEPA1B_OUT="$(mktemp -d)"
python -m experiments.djepa1b.run --workers 9
python -m experiments.djepa1b.report
python -m experiments.djepa1b.plot
python -m pytest -q experiments/djepa1 experiments/djepa1b
```

The report validates complete population traces and decision totals. When available, it checks one-turn probe metrics and population histories against dJEPA-1 exactly, as verified on the Ultra. [Summary](results/summary.csv) · [Trials](results/live.csv) · [Probes](results/probes.csv) · [Eligible frames](results/eligibility.csv) · [Run manifest](results/manifest.json). Local weights and trajectories are under ignored runs/.
