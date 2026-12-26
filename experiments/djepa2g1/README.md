# dJEPA-2G.1 · Fixed prey sources

A repeats the 2F random-floor control. B uses three rat burrows and four cricket nests. C keeps those and adds three burrows and four nests. Only replacement placement changes. The founders, four initial prey, RL-1, pursuit, prey movement, physical silk, courier schedule, juvenile reserves and opportunity attacks follow 2F.

From the spider repository with its Python dependencies active, run the following commands.

```sh
python -m experiments.djepa2g1.run --workers 10
python -m experiments.djepa2g1.report
python -m experiments.djepa2g1.view B --seed 727 --port 8091
```

The spectator shows the layout name and starts paused. Choose A, B or C at launch. The sites affect replacement only and are invisible to controllers. The runner requires new group directories. Use `--out` to choose another run root and pass that root to the report command.

## Design

The species selects a uniform random first site from its own list using the world's dedicated placement RNG. Within four feet, sample points uniformly by area. Check zone containment, impassable geometry and clearance from active bodies. If 100 attempts fail, try the next site in shuffled order. If all fail, stop with an error. No arbitrary floor fallback, feeding patch routing or extra delay. A separate observation hook records positions without touching controller state.

See `factories.py` for the fixed Level 2 coordinates. All new behavior is scoped to this experiment. The same prey movement policy runs in every group, so future learned rat or cricket controllers can be evaluated separately from changes to the replacement process.

## Findings

[Comparison](results/results.md) · [Matched chart](results/matched.svg) · [Trial metrics](results/trials.csv) · [Population trajectories](results/population.csv) · [Sites and emissions](results/manifest.json)

Both layouts increased the fraction of spider observations and web builds within ten feet of their respective sites in every matched seed. Under B, the share of builds rose from 15.25% to 46.15%. The frozen silk rule builds after meals, so this is consistent with feeding near sources without any learned anticipation.

B averaged more final spiders yet finished below A in seven pairs. C had the highest pooled maturation and lowest starvation per action. The population comparisons are exploratory. Only one arrangement per site count was tested, and nearby walls can separate points close in planar distance. Faster prey deaths also generate more replacements. Use B for a strong spatial signal in 2H and keep A and C as controls. Evaluate where a spider chooses to wait before sensing prey and whether that decision increases its own later consumption.

The original batches ran from the ChatGPT workspace with separate fresh databases per group. The repository runner packages the same placement and observation logic behind a module CLI. No changes were made to the default game or checkpoints.

## Spectator map

The header shows dJEPA-2G.1, the active group and its source counts. Amber R badges mark rat burrows and green C badges mark cricket nests. Dashed rings enclose the four-foot emission areas. Hover over a badge for its zone and coordinates. Group A has no sites. These markers are spectator-only.
