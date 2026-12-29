# dJEPA-4A.3 · Overlap and vision

## Results

Overlapping bodies caused 214,267 complete blackouts in 392,102 spider-turns (54.65%). Of 214,512 total blackouts, 80 had no enclosing body and 165 remained black after removing enclosing bodies. The effect touched 3,964 of 4,252 spiders (93.2%). Juvenile and adult rates were 58.8% and 35.3%. The median observed episode lasted three turns, the 90th percentile 25. Episodes lasting ten turns or longer produced 78.6% of lost views.

| Layout | Overlap blackouts | Views | Pooled rate | Equal weight per cavern |
|---|---:|---:|---:|---:|
| A random | 77,774 | 145,483 | 53.46% | 51.95% |
| B seven factories | 75,687 | 129,662 | 58.37% | 51.36% |
| C fourteen factories | 60,806 | 116,957 | 51.99% | 52.72% |

Large populations contribute more views. The layout ordering changes under equal weighting. These observations do not establish a factory effect. Another living spider enclosed the eye in 99.5% of overlap blackouts. Multiple bodies enclosed it in 71.8%. Only 0.36% involved identical planar anchor positions. Movement in spider_sim/ecology.py checks terrain but allows occupied destinations. The visual proxy treats the whole spider box, including leg span, as solid. Exact-coordinate deduplication or changing prey spawning alone would leave most of the problem.

## Alternatives and recommendation

| Optics | Eye enclosed, all views | Open-space recovery among 801 enclosed probes |
|---|---:|---:|
| Original | 54.69% | 0 |
| Shift forward and up | 52.36% | 96 |
| Narrow spider boxes | 44.44% | 179 |
| Both | 33.31% | 364 |
| Ignore all enclosing bodies | 0% by construction | 775 |

Ignoring bodies reveals surfaces behind them. Treat it as an upper bound, not training data. Both changes also produced 61 new full blackouts among 1,176 originally open probes. Test a smaller solid torso proxy with separate legs and explicit contact handling before choosing permanent optics. Validate against held-out seed layouts, at decision time, using both blackout rates and legitimate occlusion of prey. Any actual collision or movement change needs a separate ecological baseline.

For 4B preserve original time, actions and nonvisual observations. Flag all-zero depth as missing for visual prediction and exclude invalid target frames from the visual loss. Do not join across gaps as if adjacent. Keep and report missingness by stage and crowding. Only 57,720 of 351,390 ten-transition windows (16.4%) had no blank image. Even requiring just the endpoints to be nonblank retains 96,822 (27.6%). A strict clean-window dataset would be a selected subset. These are post-turn estimates, so recheck coverage at the actual collection point.

## Protocol

Replayed 3A.1 (growth-dependent movement and prey overlap) for 400 turns, layouts A/B/C and matched seeds 85101–85110. These are the 4A.1 seeds, including the known crowded B-85104 example. This is an exploratory diagnosis. Sample every active spider once after each completed turn. These are post-turn images, which can differ from the image immediately before an individual decision. No body, motion, spawning, policy or sensor setting was changed in the simulation.

1. Render the full 2° body-fixed view. A blackout means every one of 4,500 depth values is zero. This excludes partial occlusion and ordinary empty space, which returns the range cap.
2. Transform the eye into each other visible body’s local coordinates. Count it as enclosed when inside or touching all three box slabs. This differs from two bodies merely intersecting.
3. For each all-zero view with an enclosure, remove **only** enclosing boxes in an offline copy. If the +1° azimuth, +1° elevation receptor returns positive depth, that suffices to establish recovery. Otherwise re-render the complete view. Count overlap as causal only on recovery. Silk is transparent. This test establishes a geometric cause and does not grant the spider vision through obstacles.
4. Compare the observed eye with an eye 35% of body depth farther forward and 25% of body height higher. Compare the observed visual boxes with boxes at 60% width and depth for spiders only, leaving heights unchanged. Also test both changes together. These are hypothetical optical proxies. Count eye enclosure under each variant for every observation. Those counts exclude any additional terrain-only losses.
5. Every tenth turn sample one enclosed spider and one non-enclosed spider where available, uniformly within each group. Re-render full views under the alternatives. A diagnostic for some open space is at least 450 of 4,500 rays longer than one foot. This is not a recognition test. The paired sample overweights smaller swarms relative to the complete census. Do not pool the two strata to estimate prevalence.

## Files

- [Summary](summary.csv) and [per-cavern counts](caverns.csv). Each view has equal weight in rate. Mean_cavern gives each seed-layout run equal weight. Only_live and live distinguish exclusively living spider blockers from any living spider blocker. Same_xy requires identical planar anchor positions. Large means at least 100 active spiders, medium 20–99, small under 20. Early includes turns 1–200. Episode lengths are consecutive affected turns for one spider, truncated at death or the final observation. Long_frames counts frames in episodes of at least ten turns. Windows span ten transitions for a single actor. Ends_clear and all_clear use any all-zero depth image as invalid.
- [Matched optical probes](paired.csv). Each row is a single observer at a single turn. Hits counts enclosing boxes. Quality codes are 0 for all zero, 1 for some depth but fewer than 450 rays beyond one foot, and 2 for at least 450 such rays. Ignore removes every original enclosing box from the optical scene for that observer.

## Reproduction

Run in a fresh temporary directory in the project environment. Use only trusted local pose files. The study uses the compiled 4A.2 renderer. Wait for each stage to complete.

```sh
python -m spider_sim.retina_batch
folder=$(mktemp -d)
python -m experiments.djepa4a3.frames "$folder"
python -m experiments.djepa4a3.inspect_frames "$folder"
python -m experiments.djepa4a3.verify "$folder"
python -m experiments.djepa4a3.report "$folder"
```
