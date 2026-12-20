# RL-1 — Can the original v4 spiders improve through experience?

**One PPO training run, ten historical and ten fresh evaluation seeds.** v4 and RL-1 use deterministic goal selection for comparison. The exploration control samples v4 without learning.

| Fresh seeds | Established | Living at turn 1,000 | Egg sacs | Mean living over last 200 turns |
|---|---:|---:|---:|---:|
| A · v4 | 8/10 | 369 | 709 | 40.43 |
| B · exploration only | 7/10 | 333 | 633 | 33.68 |
| C · RL-1 | 9/10 | 432 | 837 | 41.76 |

Seed 91308 accounts for 57 of the 63 additional survivors. Historical runs rose from 7/10 to 8/10 established and 321 to 384 living. Keep v4 as the reference until replication with multiple training seeds. Across all 20 seeds RL-1 ended larger in 11, smaller in seven and tied in two. Starvation deaths per 1,000 decisions rose from 3.44 to 3.60.

![Population comparison](results/populations.png)

## What changed

On 2,235 of 640,985 RL-1 decisions the original goal head would have selected a different goal on the same history. The most common switch was seeking a mate to feeding (376 decisions, 373 successful feeds). These local comparisons cannot establish the cause of the population changes. In 31 of the 144 focused safe-food scenarios, the new policy fed longer, sought a mate less and finished with 1–8 more HP. No survival changes in the focused suite. Both policies fed in 132/144 safe cases and retreated initially in 48/48 threat cases.

[Paired outcomes](results/paired.csv) · [Goal changes](results/behavior.csv) · [First disagreement](results/first-change.csv) · [Training](results/updates.json) · [Recovery checks](results/recovery.json)

## Run the published checkpoint

The Ultra used Python 3.12, PyTorch 2.16.0, spider AI bf6d6a5 and Driftmoor 8d67b9a. Use the experimental Driftmoor checkout for DRIFTMOOR_ROOT, on the laptop normally ~/Python/Driftmoor-spider-sim. Install the dependencies from both projects. Run these commands from the spider AI repository root in an activated Python environment.

```sh
export DRIFTMOOR_ROOT="$HOME/Python/Driftmoor-spider-sim"
export RL1_OUT="$(mktemp -d)"
(cd models/rl1 && shasum -a 256 -c SHA256SUMS)
python experiments/rl1/evaluate.py published --historical
```

This runs the ten historical 1,000-turn scenarios using the bundled goal selector and the original v4 pursuit motor. The Ultra recorded eight established populations and 384 living spiders. Cross-machine runs can diverge. For the full 60-trial comparison, continue in the same shell. The evaluator reuses completed trials with matching weights. Use a new output directory when changing engine or experiment settings.

```sh
python experiments/rl1/evaluate.py published
python experiments/rl1/evaluate.py controls
python experiments/rl1/report.py
python experiments/rl1/behavior.py
python experiments/rl1/plot.py
echo "$RL1_OUT"
```

To watch seed 709, launch the viewer and open http://127.0.0.1:8084/?view=spiders then press Run.

```sh
python -m experiments.watch_learned_lifecycle --model models/rl1/gru.pt \
  --pursuit models/original-v4/spider.pt --output "$RL1_OUT/viewer-709" \
  --seed 709 --rounds 1000 --port 8084
```

The published gru.pt contains the lifecycle policy. training.pt contains the final critic, optimizer and RNG states for inspection. Repeating training starts from original v4. Intermediate trajectories stay local.

## Protocol

- A runs the original deterministic policy. B samples from the same logits at temperature 0.5, without updates. C runs the fixed tenth PPO checkpoint deterministically. Each group gets the same ten historical seeds plus 91301–91310, for 1,000 turns each. The initial hunger fraction is 0.8 for founders and hatchlings. The primary comparison is C versus A on the fresh seeds. More than two living spiders at turn 1,000 defines establishment. Seed matching fixes initial conditions. Later events can consume random numbers in a different order.
- Training uses eight new worlds per batch for 500 scored rounds, seeds 81000 + 10 × batch + 0 through 7. Batch 0 trains only the critic. Batches 1–10 sample a fixed policy within each batch and update between batches. Individual spiders have separate recurrent memories. All spiders share one policy. No critic or exploration noise is used for deployment.
- Per decision, a survivor earns 0.001, a death costs 1, and an egg sac earns 1 for each parent. Death before a turn's action is charged to the previous decision when available. There is no offspring-survival bonus. A single extra unscored round provides next hidden states for truncation. Warm-up fits discounted returns, and later critic targets use GAE with gamma 0.995 and lambda 0.95. The actor uses normalized advantages, a 0.1 PPO clip and 0.05 times KL from the original temperature-scaled policy. See train.py for optimization details.
- Only the actor head and critic are trained. Stored GRU outputs suffice because the encoder and GRU are frozen. C's original-policy comparison reads the same hidden state with the original head. This measures disagreement given the learned spider's actual history. It cannot tell us what would have happened after a different choice.
- A single optimizer run and ten fresh seeds give exploratory evidence. Large colonies supply more transitions. Death counts are normalized by decisions. Fitness and imitation accuracy are different quantities.

## Repeat training from v4

Use Python with both repositories' dependencies installed. Run from experiments/rl1. Set DRIFTMOOR_ROOT to the experimental engine checkout. RL1_OUT defaults to the ignored runs directory. Always choose a fresh directory for a new experiment. The trainer resumes completed batches and evaluation skips completed seeds. The plot requires matplotlib. The standalone check script verifies available trace data, and the original per-turn checks require the local branch-8d67b9a directory next to RL1_OUT.

```sh
export DRIFTMOOR_ROOT="$HOME/Python/Driftmoor-spider-sim"
export RL1_OUT="$(mktemp -d)"
python evaluate.py controls
python train.py
python evaluate.py C
python check.py
python report.py
python behavior.py
python plot.py
cd ../..
python -m experiments.evaluate_safe_recovery --models v4=models/original-v4/gru.pt "rl1=$RL1_OUT/train/b10/gru.pt" --pursuit models/original-v4/spider.pt --output "$RL1_OUT/recovery.json"
```
