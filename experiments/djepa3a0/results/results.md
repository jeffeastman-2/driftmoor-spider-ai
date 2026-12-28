# dJEPA-3A.0 · Replay and forecast cost

Seed 691. Each disk restore was compared with a fresh uninterrupted 2G.3 run in a separate invocation. The forecast starts with the remainder of the decision turn.

| Layout | Hatch | Decision | Disk replay turns | Fork replay turns | Snapshot KiB | Read + restore ms | Capture ms | Archived population matched |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| A | 235 | 236 | 765 | 100 | 607.2 | 4.29 | 5.97 | Yes |
| B | 88 | 89 | 912 | 100 | 580.5 | 4.47 | 4.95 | Yes |
| C | 171 | 172 | 829 | 100 | 594.5 | 4.11 | 5.40 | Yes |

## Measured wall time in seconds

One pair evaluates the proposed action and one outward step with the same draw. Each branch includes restoring the in-memory decision and reseeding. Capturing that decision is a separate one-time cost. The last three columns show median pair times by layout.

| Horizon | Pairs | Median branch | Median pair | Pair range | A | B | C |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 9 | 0.360 | 0.716 | 0.525–0.906 | 0.553 | 0.888 | 0.716 |
| 25 | 9 | 0.913 | 1.827 | 1.506–2.274 | 1.521 | 2.216 | 1.827 |
| 100 | 9 | 7.067 | 14.134 | 10.145–20.017 | 11.620 | 14.134 | 18.718 |

A single first-brood decision per layout limits generalization. Each timing is a separate rollout. In a planner, readings at 10 and 25 can come from the same 100-turn trajectory. Costs depend on population and machine load. These timings measure feasibility only.

[Raw timings and replay counts](measurements.json)
