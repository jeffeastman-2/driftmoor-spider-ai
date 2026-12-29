# dJEPA-4A.1 · Gravity and body-fixed retinal sampling

The existing passive 4A sensor now returns a unit gravity vector in body coordinates (forward, left, up). The spectator shows it on a fresh launch of `python3 -m experiments.djepa4a.view B`. Upright reads (0, 0, −1), inverted reads (0, 0, 1). No policy receives the new inputs. Body-fixed grids follow roll, pitch and heading without gravity correction. This experiment measures optical sampling, not a learned benefit of gravity or ceiling locomotion.

## Decision for 4B

Use 2° point samples for an offline training corpus if spatial detail matters, or 4° for a cheaper detection pilot. Keep the existing live default until rendering is faster. Both detected 161/165 visible observations under 10 ft. At least four pixels represented the prey in 148/165 observations at 2° and 86/165 at 4°. A pixel count measures footprint, not recognition or silhouette quality. No minimum prey size or detection threshold was imposed.

| Design | Output pixels | Casts | Rat hits / 85 | Cricket hits / 80 | Median pixels rat / cricket | Median CPU ms |
|---|---:|---:|---:|---:|---:|---:|
| Original | 122 | 122 | 50 | 59 | 1 / 1 | 6.61 |
| 4° point | 1125 | 1125 | 82 | 79 | 2 / 6 | 60.82 |
| 4° area | 1125 | 4500 | 80 | 75 | 3 / 6 | 244.64 |
| 2° point | 4500 | 4500 | 83 | 78 | 9 / 23.5 | 238.51 |
| 2° area | 4500 | 18000 | 83 | 77 | 12 / 24.5 | 958.04 |
| 1° point | 18000 | 18000 | 83 | 79 | 40 / 95 | 951.11 |

Hits and median footprints include all reference-visible pairs under 10 ft, including zero-pixel misses. Between 10 and 20 ft, 4° point detected 51/133 rats and 103/113 crickets, versus 91/133 and 109/113 at 2°. Between 20 and 30 ft, 2° point detected 59/193 rats and 134/143 crickets. Ground-level crickets have larger authored boxes than rats.

The area design takes the nearest first surface among four quadrant centers. This approximates angular coverage and can discard prey when the floor or another surface wins. It reduces output size but saves no ray casts relative to the finer source grid. These findings apply to that pooling rule. The grids are cell-centered and not nested, so a finer grid can lose individual hits.

## Protocol

Fresh seeds 85101–85110, each in A, B and C under 3A.1. Every fifth turn through 350, independently sample up to two living spiders per cavern, then pair each with each active prey. Of 16,672 pairs from 4,168 views, 14,108 were beyond range, 1,714 blocked, 65 outside the sampled angular envelope, 38 touching or overlapping the eye and 747 reference-visible. Repeated observations are correlated. Small differences in this ten-seed pilot are descriptive.

The reference is the union of the prior 4A audit probes (including target face samples) and all new rays. It can miss very thin exposures. Distance is eye to closest box surface in feet. Front covers ±90° horizontally and ±30° vertically. Rear covers the remaining 180° and ±20°. The offline counter crops dense images to a conservative sphere around each target, retaining complete pooling blocks. Eight full-view spot checks across species and ranges matched. This acceleration and target identities are audit-only.

Timings use Python process CPU time for a complete single-spider render from stored poses with webs and terrain, excluding pose capture, disk, controller, neural processing and UI. One matched view per cavern, turns 20 through 335 in 35-turn increments by seed, randomized design order, warm-up on the original. Ten workers, 30 views per design. This is the current scalar implementation, not a limit on optimized throughput.

## Reproduce

Use the project environment. Load only your own trusted temporary pickle files.

```sh
folder=$(mktemp -d)
python -m experiments.djepa4a1.sample "$folder"
python -m experiments.djepa4a1.compare "$folder"
python -m experiments.djepa4a1.bench "$folder"
python -m experiments.djepa4a1.report "$folder"
```

See [summary.csv](summary.csv) for distance and layout splits, [visible.csv](visible.csv) for paired pixel counts and [cost.csv](cost.csv) for raw milliseconds. Use `spider_sim.retina_grids.render_grid(geometry, frame, actor, step=2, area=False)` for the 90 × 30 forward and 90 × 20 rear option. No model was trained.
