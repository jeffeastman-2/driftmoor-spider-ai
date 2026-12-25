# dJEPA-2E juvenile reserves

[Paired results](results/README.md) · [Trial data](results/trials.csv) · [Manifest](results/manifest.json)

Ten 1,000-turn trials per condition, matched by seed. Controls repeat dJEPA-2D
Group C. Both use frozen RL-1 with scripted single-sheet building, immediate
rat and cricket replacement, alternating 100-turn couriers, 50% founder
hunger, 50-turn incubation and 16 offspring with six HP per brood.

| Juvenile setting | 2D-C | 2E |
|---|---:|---:|
| Starting hunger | 90% | 40% |
| Increase per turn | 2 percentage points | 1 percentage point |
| Unfed death turn without injury | 10 | 65 |
| Minimum age for maturity | 100 | 200 |
| Food required for maturity | 0.5 | 0.5 |

The initial reserve is represented by lower hunger. Feeding, growth, combat
and prey selection are unchanged. No cannibalism or new training is included.
The three settings change together, so this comparison cannot isolate any
one effect. Compare adult counts alongside total population because late
broods may still be immature. The maturation fraction pools offspring
across all seeds and excludes broods too young to mature by the cutoff.

Run from the spider repository in the existing Driftmoor environment with
a fresh output directory. The report checks the rerun against the archived
2D-C rows and validates population accounting before printing results.

```sh
python -m experiments.djepa2e.run --workers 12 --out experiments/djepa2e/runs-repeat
python -m experiments.djepa2e.report experiments/djepa2e/runs-repeat
```

## Live viewer

Run `python -m experiments.djepa2a.view --population E --port 8088`.
Select **Run / resume** above the map. Each map waits two seconds by
default before requesting the next round. Keep the tab visible and the
slider at the latest frame. The map's Play button replays recorded history.
Use `--interval 3` for three seconds per frame. Benchmarks run independently.
