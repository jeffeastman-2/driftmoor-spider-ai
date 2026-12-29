# 4A retinal resolution audit

In 30 runs, the 122-ray retina missed 457 of 601 geometrically visible prey observations. This measures presence on at least one ray in a single frame. It says nothing directly about recognition, tracking, feeding or survival.

## Sampling

We ran the 3A.1 ecology for 350 turns in A, B and C for each seed 84101–84110. Every fifth turn after movement, an independent RNG sampled two living spiders without replacement. Each of 4,200 views was paired with four active prey. We weighted observations equally, so a continuously visible animal can count repeatedly. The design gives each sampled turn equal weight even as swarms grow.

Of 16,800 pairs, 14,228 were beyond the range cap, 6 had the eye in or touching the prey box, 27 had no sampled point within the angular and range limits, and 1,938 appeared occluded. Overlap was excluded because multiple boxes can tie at zero. The remaining 601 had at least one unobstructed first hit in the union of all candidate rays and target-directed probes (center plus a 5 × 5 lattice on each face, slightly inset). The reference is approximate. Very narrow exposed fragments can escape every probe, biasing reported misses downward. Silk is transparent. The audit cross-checked the current grid against the spectator renderer for every in-range non-overlap pair.

## Misses by design

| Design | Rays | Rat misses / 350 | Cricket misses / 251 |
|---|---:|---:|---:|
| Current | 122 | 302 | 155 |
| Uniform 5° horizontal, original elevations | 290 | 284 | 129 |
| Original bearings with six extra downward rows | 290 | 269 | 145 |
| Both changes | 722 | 215 | 98 |
| Current plus level band every 5° | ≤482 | 140 | 58 |
| Current plus level band every 2.5° | ≤842 | 69 | 25 |
| Current plus level band every 1.25° | ≤1,562 | 36 | 18 |
| Current plus body-relative ±12° in 1° steps every 1.25° | ≤7,322 | 19 | 9 |

The extra downward rows use −2°, −3°, −4°, −6°, −8° and −14° relative to the body. The exploratory level band uses −1.6°, −2.8°, −5°, −9° and −16° relative to the world horizon, follows heading and clips to the original body-relative vertical field. It assumes knowledge of gravity. It uses no prey locations. The level and symmetric alternatives were added after inspecting the initial results. Validate on fresh seeds and benchmark before adopting. Counts are upper bounds before clipping or deduplication.

| Existing retina | Rat miss % | Cricket miss % |
|---|---:|---:|
| A | 84.6 | 66.0 |
| B | 86.0 | 55.8 |
| C | 87.6 | 62.5 |
| Center in forward hemisphere | 79.1 | 53.9 |
| Center in rear hemisphere | 100.0 | 80.8 |
| Under 5 ft | 24.1 | 2.9 |
| 5 to under 10 ft | 65.7 | 42.1 |
| 10 to under 20 ft | 92.6 | 67.6 |
| 20 ft and beyond | 96.3 | 83.6 |

Distance is eye to nearest box surface. Approximate 95% seed bootstrap intervals for current misses were 82.4–89.4% for rats and 55.2–66.9% for crickets. For each species, resample the ten seed blocks with replacement, keeping all layouts and turns together, then divide total misses by visible observations. Use Python random.Random(42).choices on sorted seed blocks, 10,000 replicates, sorted indices 250 and 9749. Ten independent seeds limit precision.

## Reproduction

From the repository root in the spider environment, run the following. Only use locally generated trusted pose files.

```sh
folder=$(mktemp -d)
python -m experiments.djepa4a.sample "$folder"
python -m experiments.djepa4a.audit "$folder"
```

The temporary results.csv contains all pairs. The accompanying visible.csv retains only the denominator used above. A 1 means at least one hit and a 0 means missed. The level25 and level125 columns correspond to the two finer level bands.
