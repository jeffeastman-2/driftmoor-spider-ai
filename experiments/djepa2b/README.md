# dJEPA-2B · Connected web strategies

These are three scripted teachers with the published RL-1 controller.
There is no training or model selection. Each strategy gets the same ten
historical seeds, 1,000 rounds per seed and two founders at 80% hunger.

## Ultra results

| Strategy | Established | Living at 1,000 | Mean total over final 200 rounds | New sheets | Web-only observations |
|---|---:|---:|---:|---:|---:|
| No building (2A B) | 8/10 | 364 | 395.9 | 0 | 0 |
| Single sheets (2A C) | 9/10 | 390 | 427.9 | 503 | 0 |
| Perimeter | 8/10 | 344 | 360.0 | 481 | 0 |
| Tripwire | 7/10 | 250 | 286.9 | 917 | 3 |
| Interception | 8/10 | 410 | 350.3 | 152 | 0 |

Interception led at the endpoint and beat each control on six seeds.
Its late recovery makes the endpoint sensitive to the stopping turn. The
final 200-round mean is a post-run diagnostic. Single sheets led on that
measure and on establishment. These ten reused seeds give no clear evidence
that connected building consistently improves survival.

Only tripwires delivered exclusive observations, all three on seed 727.
Of 61 planned runs at least 65 ft long, five reached 13 consecutive new sheets.
Effective range, route interruption and the cost of construction all matter.
Test on fresh seeds before choosing a teacher for training.

## What each spider does

| Strategy | Where it builds | Intended layout |
|---|---|---|
| Perimeter | Its position after feeding | Eight sheets surrounding an open 5 ft square. Requires room for a full ring before it starts. |
| Tripwire | Its position after feeding | The longest straight cardinal run that fits the floor, from two to fourteen sheets. |
| Interception | A nearby crossing with repeated small-creature traffic | Three to five sheets perpendicular to the observed travel direction. |

After a successful feed, the teacher can start a project if hunger is at most
15%, HP is at least half, and 100 rounds have passed since the last start.
It yields to the frozen controller if damaged, below half HP, above 60%
hunger, receiving a courtship signal, blocked or unable to spin. Abandoned
projects leave their existing silk in place. Every move and spin uses an
ordinary turn, including the approach to the first edge. A successful spin
costs one percentage point of hunger. Actor memory is held during scripted
actions. The teacher has its own per-spider memory.

The layout planner can query static floor geometry and the spider's position.
Interception remembers 40 rounds of visually detected non-spider traffic
up to 1 ft wide. It counts motion of at least 0.5 ft between consecutive
observations, grouped by 5 ft midpoint and dominant axis. Two observations
within the same bin suffice, including repeated movement by one animal.
The teacher looks within 15 ft of the feeding spider. It cannot see hidden
prey or use their future paths. All three strategies use Driftmoor's placement
and movement checks, including partial movement and trampling.

## Interpretation

Compare against the saved dJEPA-2A groups B (no construction) and C (single
sheets). Driftmoor advanced from f5b563f to a343848 between experiments.
The intervening commit added creature profiles outside the trial scene.
The scene, mechanics, seeds and model hashes are unchanged. The controls are
historical. The same seed fixes initial conditions but different actions can
change subsequent random draws.

- Established means more than two survivors at turn 1,000. Each cavern is one
  replicate. A final count of one is a failed establishment, not extinction.
- A start counts an attempted route, even if blocked before the first spin.
  Completion counts reaching the last planned sheet. The report checks for
  rejected spins. Existing damaged silk may be reinforced. A completed route
  can lose connectivity when a creature tears a sheet.
- Long starts are tripwire plans of at least 65 ft. The lines_65ft column
  counts runs of 13 or more consecutive same-direction new sheets with one
  intervening movement turn. This measures construction, not intact lifetime.
- Web-only contacts count tracks detected exclusively via silk per spider
  decision. Repeated sightings can count more than once. This measure omits
  effects on travel speed, bearings and mating signals. The spiders already
  have 60 ft darkvision, and each trial lasts only 100 game minutes.
- A live sheet count includes the three authored sheets when intact.
  Deaths and feeding totals scale with the number of active spiders.

[Summary](results/summary.csv) · [Per-seed comparison](results/paired.csv) ·
[Trials](results/trials.csv) · [Population history](results/population.csv) ·
[Figure](results/comparison.png) · [Engine and weights](results/manifest.json)

## Running

Use the research environment with the sibling Driftmoor checkout and LATN.
Run the commands from the research repository root. Each viewer and benchmark
creates its own database. For repeated runs choose an unused output directory
with `--out` and give the report the same path with `--runs`.

```sh
python -m experiments.djepa2a.view --seed 691 --port 8083
python -m experiments.djepa2a.view --strategy tripwire --seed 743 --port 8084
python -m experiments.djepa2b.run --workers 20
python -m experiments.djepa2b.report
python -m pytest -q tests experiments
```

The viewer starts paused. Choose **Run / resume** for live play.
The map's **Play** button replays saved positions. Silk overlays show current
condition. The strategy choices are C, perimeter, tripwire and interception.
