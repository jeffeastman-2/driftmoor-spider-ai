# November 28, 2026 Spider baseline

Use these checkpoints together with the learned lifecycle controller.

- `--model models/original-v4/gru.pt` loads the corrected safe-recovery v4 lifecycle GRU.
- `--pursuit models/original-v4/spider.pt` loads the pursuit-imitation v1 spider policy.

Run `shasum -a 256 -c SHA256SUMS` in this directory before loading.
To restore the Ultra launchers, copy both .pt files into the launchers’ sibling directory named `original-v4`.

The [starting hunger comparison](../../experiments/results/starting-hunger-10x1000-v1.json) records the original 1,000-turn trials. At 80% starting hunger for founders and hatchlings, seven of ten populations survived. Individual counts can vary across runs.
