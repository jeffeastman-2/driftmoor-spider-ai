# dJEPA-4A.4 · Solid spider torsos

The 4A.4 baseline is opt-in. Launch the spectator from the project environment with `python -m experiments.djepa4a4.view B --seed 85104 --port 8106`. The observer panel retains the compact 4A preview. The study uses the full 2° retina. Prior launchers and the trained policies remain unchanged.

## Design

Each living spider reserves a circular footprint with a target diameter of 60% of its current leg span. An adult with a four-foot span reserves a 2.4-foot diameter. The visual torso is a conservative inscribed box (1.2 ft wide, 1.6 ft deep and 1.2 ft tall at full size). The eye lies above the support point at the old half-height, so pitch rotates the view around its center. These are modeling choices, not measured anatomy. Leg span remains available for existing interactions, and legs may overlap. No spider receives ground truth or retinal inputs.

A straight move stops just before first contact with another living spider's footprint. There is no sidestepping, pushing or sliding around a neighbor. The sweep also applies after boundary corrections. Existing nursery checks gain a torso clearance check. Existing radii are reserved during growth. Crowded bodies can enlarge only to the available gap, retrying later in stable spider order. Leg development and maturation rules stay unchanged. Non-spiders, dead bodies and prey spawning retain previous rules. This models planar spider-to-spider exclusion, not general 3D collisions.

## Matched 400-turn comparison

The 30 runs use ten matched seeds 85101–85110 across all three layouts. Archived 4A.3 frames supply the old baseline. The optics control re-renders those same trajectories with smaller, centered visual boxes at nominal size and no movement changes. The 4A.4 runs also enforce physical separation. All arms use the 4A.3 definition: every depth is zero and removing only objects enclosing the eye restores positive depth. Values below pool spider-turns. See [summary.csv](summary.csv) for equal-weight cavern means and [caverns.csv](caverns.csv) for paired observations.

| Layout | 4A.3 blindness | Optics alone | 4A.4 blindness | Hatchlings | Alive at 200 / eligible | Living at 400 |
|---|---:|---:|---:|---:|---:|---:|
| A random | 53.46% | 32.34% | 2.31% | 752 | 131 / 208 | 600 |
| B seven sites | 58.37% | 36.80% | 1.91% | 688 | 68 / 128 | 594 |
| C fourteen sites | 51.99% | 31.32% | 3.11% | 752 | 136 / 224 | 601 |
| All | 54.65% | 33.51% | 2.48% | 2,192 | 335 / 560 | 1,795 |

All 30 pairs improved on blindness. No living spider caused any of the 5,357 new blackouts in 216,120 views. Inactive lizards accounted for 4,648 (86.8%). See [blockers.csv](blockers.csv). Every post-turn live pair passed the separation check (tolerance 1e-8 ft). Leg-span disks intersected in 195,139 pair-turns. The simulation counted 87,877 movement clips and 27,442 constrained growth checks including retries. Only the physical treatment records these counters.

The baseline had 4,192 births, 681/800 alive at 200 (85.1%) and 3,807 living at turn 400. The new pooled age-200 survival is 59.8%. Only offspring born by turn 200 qualify. 24 old and 20 new caverns contributed eligible broods. A run with no eligible brood contributes no denominator. Survival and maturation are distinct. A total of 207 new eligible spiders were mature at age 200. Of the final population, 276 were adults and 1,519 juveniles. These are descriptive results with changed cohort composition and ten seeds per layout. This experiment cannot attribute losses to a particular behavior or establish long-run stability.

Windows with ten transitions and no all-zero image rose from 57,720/351,390 (16.43%) to 185,401/194,464 (95.34%). These are post-turn windows, not decision-time training sequences. Check action-time coverage and test congestion around food and mates before attributing any survival change to learning. The optics-only control preserved birth and survival counts exactly.

## Reproduction

Use only trusted local archives. If needed, regenerate the old poses and zeros with the 4A.3 frames and verify modules. Set OLD to that output folder. The new study requires the local 4A.2 native build.

```sh
python -m spider_sim.retina_batch
NEW=$(mktemp -d)
python -m experiments.djepa4a4.frames "$NEW"
python -m experiments.djepa4a3.verify "$NEW"
python -m experiments.djepa4a4.optics "$OLD" "$NEW/optics"
python -m experiments.djepa4a4.report "$OLD" "$NEW"
python -m experiments.djepa4a4.blockers "$NEW"
```
