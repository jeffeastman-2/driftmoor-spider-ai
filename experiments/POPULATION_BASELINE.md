# Population baseline and starting-hunger experiments

Recorded November 28; documented December 6, 2026. These are completed
parameter sweeps, not proposed defaults or new training runs.

## Fixed conditions

- Ten seeds: 631, 647, 659, 673, 691, 709, 727, 743, 761, 773.
- 1,000 six-second rounds per seed in each of three conditions.
- Code checkpoint `6eb383e`; fixed `safe-recovery-model-v4/gru.pt` lifecycle
  weights (152-input v3 schema) and `pursuit-imitation-v1/spider.pt` motor.
- Learned spider goals and pursuit; other species scripted. Shadowbeasts ignore
  rat/cricket-sized prey, and replacements retain the same diet. No beast feeding.
- Current recovery/30% courtship-cutoff profile; unchanged hunger growth,
  starvation, food quantities, healing, hatching and respawn rules.
- No training, online learning, grace period or guaranteed founding reproduction.

Initial positions and HP were checked against the same-seed baselines. Model
hashes match. In the hatchling-only comparison all first-egg turns match, every
birth was checked for initial hunger 0.5, and the full no-hatch decision histories
in seeds 647 and 773 match exactly. After the intervention changes an action,
later dice/event ordering can diverge; this is not a synchronized future dice tape.

## Results

| Measure | Founders 80%, offspring 80% | Founders 50%, offspring 80% | Founders 50%, offspring 50% |
|---|---:|---:|---:|
| Established groups at turn 1,000 (>2 living spiders) | 7/10 | 8/10 | 8/10 |
| Extinct populations | 3 | 0 | 0 |
| Lone survivors | 0 | 2 | 2 |
| Total living spiders at turn 1,000 | 308 | 314 | 484 |
| Median endpoint population across ten seeds | 37 | 35.5 | 54.5 |
| Mean population across seeds, final 200 turns | 35.943 | 37.124 | 48.068 |
| Highest individual-run peak | 77 | 81 | 117 |
| Egg sacs | 630 | 700 | 890 |
| Starvation deaths | 947 | 1,093 | 1,303 |
| Total deaths | 958 | 1,100 | 1,314 |

Starting the founders less hungry rescued groups in 631 and 709 but lost the
previously successful group in 647, which retained one male. Seed 773 also
retained a male without reproducing. Both females ultimately starved after
Shadowbeast injuries. These early-pair losses are accepted ecological outcomes,
not by themselves proof of a learned-controller defect. No activation delay was
introduced. Clear repeated decision errors can still warrant separate study.

Giving each hatchling an additional 30 unfed rounds before maximum hunger has
a larger continuing effect: final population rises 54% versus founders-only,
and the final-200-turn mean rises 29%. Seven established seeds end larger and
one unchanged. Births now supply extra nutritional reserves in every generation;
this is an ecological-rule effect with unchanged weights, not evidence of
improved learning. Higher death totals accompany more births and living actors;
they are not a normalized mortality comparison. No equilibrium claim is made.

## Defaults, artifacts and reproduction

All three sweeps use isolated output directories. The runtime default remains
80% for founders and offspring; only the learned viewer's existing recovery /
30% mating cutoff profile is enabled by its launcher. The 50% settings were
worker-local overrides, restored after each case, and did not change the live UI.

[Portable aggregates and paired checks](results/starting-hunger-10x1000-v1.json)
are tracked. Raw histories, plots and standalone batch/report drivers are outside
Git under `~/Documents/ChatGPT/White Fang/experiments/`:

| Directory | Intervention |
|---|---|
| `large-prey-10x1000-20261128` | Original 80/80 reference |
| `founder-hunger50-10x1000-20261128` | Founders only at 50% |
| `all-spider-hunger50-10x1000-20261128` | Founders and offspring at 50% |

Each directory contains `run_batch.py`, `manifest.json`, `results.json`,
`summary.json`, per-seed compressed decisions/population traces and plot/report
scripts. The latter two also contain `compare.py` and `comparison.json`.
Drivers refuse to overwrite existing manifests: copy a driver to a new artifact
directory for a fresh repeat and retain its model hashes and matched seed list.
Normal evaluator CLI runs include teacher controls automatically, unlike these
ten-trial learned-controller-only drivers. There is no first-class CLI hunger
profile flag yet; do not edit a global constant in a live process to reproduce
a batch. Turn these interventions into explicit configuration before production.
