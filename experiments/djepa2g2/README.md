# dJEPA-2G.2 · Spiderling development

[Comparison](results/results.md) · [Seed differences](results/paired.csv) · [All trials](results/trials.csv)

The frozen RL-1 policy still evaluates all nine goals. While a spider is in the juvenile registry, 2G.2 sets the scores for seeking, approaching and courting a mate to negative infinity before computing probabilities and selecting a goal. All other scores retain their ordering. The network and pursuit memory each advance normally. The existing silk rule retains priority. Becoming an adult requires both 200 turns after hatching and 0.5 food units. The first choice after maturation uses the unmasked scores.

## Spectator

From the spider repository run `python3 -m experiments.djepa2g2.view B --seed 691 --port 8094`. Use an available port for additional sessions. A is random floor, B has three rat burrows and four cricket nests, and C has six and eight. The 2G.1 viewer still runs the unmasked controller.

Small silver spiders and trails denote juveniles. Hover over a spider for age and separate food and age progress. Adults use the existing male and female colors. The history slider restores each earlier stage. Founder ages are unknown. Observer history never enters the network.

## Experiment

With the spider virtual environment active, use a fresh output folder.

```sh
python -m experiments.djepa2g2.run --out experiments/djepa2g2/runs-repeat --workers 10
python -m experiments.djepa2g2.report experiments/djepa2g2/runs-repeat --out experiments/djepa2g2/runs-repeat/results
```

The paired controls add counters to 2G.1. The report checks the shared trial metrics and the entire per-turn population against the archive. Every eligible brood must partition into deaths by age 200 and survivors. An immature spider alive at age 200 counts as a survivor, including if it dies later. Pooled rates weight larger broods more heavily. Paired differences weight each eligible seed equally. All results concern the same ten initial seeds with unchanged layouts, prey policies, replacement timing and neural checkpoints.

## Optional growth speed

Run `python3 -m experiments.djepa2g2.view B --seed 691 --port 8095 --growth-speed` for a separate viewer treatment. The age-based cap is 5 + 25 × min(age / 200, 1) feet per turn. Roaming uses at most half the cap. Chases can use the full cap. Neither will lengthen a shorter requested step. The current motor typically requests 5 ft roaming and up to 10 ft chasing, so the cap mainly affects the first 40 turns. Food still gates reproductive maturity. This option is excluded from the benchmark.

Egg sacs are visible from laying until successful hatching. The history slider restores them when rewound. Empty sac records remain available to the lifecycle and audit.
