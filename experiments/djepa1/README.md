# dJEPA-1 — How should a Driftmoor spider learn its representation?

dJEPA names the Driftmoor investigation of joint embedding predictive architectures. This first comparison covers spiders. Creature-specific observations, goal labels and motors limit any inference about other creatures or NPCs.

**Imitation gave the strongest live results of the three matched arms.** The hybrid had a small advantage on feeding prediction. The predictive-only representation was weak for goal selection, including against a random-feature control. None of the three experiments changed the deployed v4 or RL-1 models.

| Frozen representation | Goal accuracy | Macro F1 | Death AP | Feeding AP | Established at turn 500 | Egg sacs |
|---|---:|---:|---:|---:|---:|---:|
| Imitation | 91.20% | .842 | .828 | .814 | 7/30 | 135 |
| Prediction | 71.84% | .513 | .155 | .768 | 0/30 | 0 |
| Hybrid | 91.15% | .840 | .767 | .823 | 4/30 | 93 |
| Random features | 73.95% | .587 | .355 | .735 | — | — |

The 30 trials per arm reuse ten world seeds across three initialization seeds. Established means more than two living spiders. Imitation established 2, 2 and 3 groups for initializations 83, 137 and 251. Hybrid established 1, 3 and 0. Original v4 established 4/10 on these same seeds, with six lone survivors. It used its own corrected training history, nonlinear actor and normal goal and meal memory. It is an external reference. These are exploratory results with substantial variation by seed.

## Design

- Generate 30 teacher-controlled, 300-turn caverns with original v4 pursuit and current lifecycle rules. Split by whole cavern into 16 training, four validation and ten test seeds. The split contains 34,531 / 10,424 / 41,024 decisions. Each sequence belongs to one spider. No hidden state crosses births.
- Initialize the same 152 → 128 → 64 encoder plus GRU(64) from scratch in each arm. Zero nine previous-intent fields and recompute the closest visible meal, eliminating remembered teacher target preferences. Last executed action and observed feedback remain available. All data follow a teacher policy, even for label-free training.
- Fit 20 epochs with the same ordering and initialization within each replicate. Imitation uses inverse-square-root class-weighted goal cross entropy. Prediction uses current hidden state and command descriptors to predict a layer-normalized next hidden state from a stop-gradient moving target (2% update), with Smooth L1, a variance floor and covariance penalty. Exclude final transitions lacking a successor. Hybrid sums both losses. Training fixes sample exposure and optimizer steps, with extra computation in arms using prediction. No validation-based checkpoint selection.
- Freeze both perception and memory. Discard training heads. Fit identical standardized linear readouts on training histories for nine teacher goals and two binary events, feeding and death during the current and next nine rounds. Exclude starts after round 291 for both event labels. The goal readout receives teacher labels in **every** arm, including random features. AP is average precision, higher is better. Brier score measures probability error, lower is better. Test death prevalence was 1.4%, feeding prevalence 41.4%. Metrics pool decisions within a replicate, then average replicates equally. Larger populations contribute more decisions.
- Test the frozen goal readout without exploration in ten other caverns (32101–32110), 500 turns each, with v4 pursuit, matching input masks, nearest-meal execution and fresh recurrent state at birth. All 30 predictive-only populations died before producing an egg sac. The nonlinear training actor is never used for these transfer runs. This evaluates the representation under a linear readout, not its best possible controller.
- The auxiliary action check uses the final online encoder as a common target within a checkpoint. Shuffling commands five times raised next-state loss in all six predictive and hybrid fits. Those losses cannot rank different latent spaces. Previous action is visible in the next observation, so the predictor can learn action feedback without learning ecology. No counterfactual action ranking or planning was tested. Prediction-only effective rank averaged 11.61 on **training** states, excluding a completely constant embedding but not partial collapse.

## Reproduce

From the spider AI root with the dependencies for both repositories installed, use the experimental engine (Ultra commit 8d67b9a). The local default output is experiments/djepa1/runs. Use a fresh folder for a repeat.

```sh
export DRIFTMOOR_ROOT="$HOME/Python/Driftmoor"
export DJEPA_OUT="$(mktemp -d)"
python -m experiments.djepa1.collect
python -m experiments.djepa1.fit
python -m experiments.djepa1.live
python -m experiments.djepa1.diagnostics
python -m experiments.djepa1.report
python -m pytest -q experiments/djepa1
```

The report writes to $DJEPA_OUT/report. The Ultra tables are in [summary](results/summary.csv), [per-initialization probes](results/probes.csv), [per-cavern probes](results/by_seed.csv), [data manifest](results/data.json) and [live outcomes](results/live.csv). Weights and histories stay under ignored runs. Probe files require the custom Readout in live.py.

## Next test

Hold the corpus, probe protocol and evaluation seeds fixed. Mask action echoes in the future target and compare one-step prediction with 5- and 10-turn targets. Include the same random-feature control. Test held-out decision quality before using any predictor to override v4 or RL-1.
