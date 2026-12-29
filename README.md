# Driftmoor Spider AI

Watch a spider colony hunt, build webs, raise broods and compete for food in
Level 2 of the Echoing Caverns. Each spider has its own recurrent memory.
The colony shares trained weights. Rats, crickets and couriers follow scripted
policies, and Driftmoor resolves movement, sensing, web contact and combat.

**Try the seven-site cavern with seed 691.** The first 16 spiderlings hatch
at turn 88 in the tested build. Look for smaller silver spiders, hover to
inspect growth, and use the history slider to replay a chase.

[Hunting outcome model](experiments/djepa3d/README.md) ·
[Oracle observability](experiments/djepa3c/README.md) ·
[Matched hunting decisions](experiments/djepa3b1/README.md) ·
[Hunting oracle pilot](experiments/djepa3b/README.md) ·
[Revised prey baseline](experiments/djepa3a1/README.md) ·
[Dispersal oracle pilot](experiments/djepa3a/README.md) ·
[Forecast benchmarks](experiments/djepa3a0/results/results.md) ·
[Learned dispersal](experiments/djepa2g4/README.md) ·
[Survival and dispersal](experiments/djepa2g3/results/results.md) ·
[Experiment guide](experiments/README.md) · [Controller design](DESIGN.md)

## Setup

Use Git and Python 3.12. The commands below are for macOS or Linux. Start in
a parent directory where you want three sibling checkouts. One virtual
environment in Spider AI is sufficient for the spectator.

| Repository | Local directory | What it provides |
|---|---|---|
| [Spider AI](https://github.com/jeffeastman-2/driftmoor-spider-ai) | `driftmoor-spider-ai` | Controllers, checkpoints, experiments and viewer |
| [Driftmoor](https://github.com/jeffeastman-2/Driftmoor) | `Driftmoor` | Game engine, rules, cavern geometry and map renderer |
| [Layered ATN](https://github.com/jeffeastman-2/layered-atn) | `LATN` | Driftmoor's natural-language parser, installed as the Python package `latn` |

If you already cloned Spider AI, start one directory above it and skip that
clone command. Keep the folder names and capitalization shown below.

```sh
git clone --depth 1 https://github.com/jeffeastman-2/layered-atn.git LATN
git clone --depth 1 https://github.com/jeffeastman-2/Driftmoor.git
git clone --depth 1 https://github.com/jeffeastman-2/driftmoor-spider-ai.git
cd driftmoor-spider-ai
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r ../Driftmoor/requirements.txt -e ../LATN
python -m pip check
```

The two neural checkpoints ship with this repository. No training, external
weight download, GPU, model server, Ollama setup or API key is needed to
watch the spiders. The separate [Driftmoor campaign](https://github.com/jeffeastman-2/Driftmoor#quick-start)
has additional requirements for its LLM-driven characters.

## Watch a colony

Run these commands from `driftmoor-spider-ai`. Reactivate the environment
with `source .venv/bin/activate` whenever you open a new terminal.

```sh
python -m experiments.djepa2g4.view B --seed 691 --port 8097
```

Open [the local spectator](http://127.0.0.1:8097/?view=mature). It starts
paused. **Mature spiders only** filters the left pane while keeping the whole brood on the map. Switch to **All spiders** for juvenile decisions. Click **Run / resume** or **One round** to advance the simulation.
The map's **Play** button replays recorded turns. Keep the viewer tab visible
during live playback. **Restart with new seed** begins a new episode.
Stop the server with Ctrl+C.

| Layout | Rat burrows | Cricket nests | Replacement rule |
|---|---:|---:|---|
| A | 0 | 0 | Random valid cavern floor |
| B | 3 | 4 | Random site of the same species |
| C | 6 | 8 | More distributed sites, including B's seven |

Replace `B` in the command with `A` or `C` to change layout. Amber R badges
and green C badges mark the four-foot spawn areas for observers. Spiders
receive no factory coordinates. Empty egg sacs disappear from the 2G.2 through
2G.4 maps at hatching. Silver juveniles acquire adult colors after reaching
both 200 turns of age and 0.5 food units.

### Setup checks

- **Missing Python module** — Run `python -c "import sys, torch, aiohttp, latn; print(sys.executable)"`.
  The interpreter should be inside Spider AI's `.venv`. Reinstall the three
  dependencies listed in Setup in that environment if necessary.
- **Engine checkout missing** — Confirm `../Driftmoor/engine` exists. For a
  different location, set `DRIFTMOOR_ROOT` to the absolute Driftmoor checkout
  before starting Python and adjust the requirements path accordingly.
- **Address already in use** — Choose an unused port such as `--port 8102`
  and open the same port in the browser.
- **VS Code** — Open the Spider AI folder and select `.venv/bin/python`
  with **Python: Select Interpreter**. The viewer creates a fresh world
  database and writes local episodes under `experiments/djepa2a/runs-ui/`.

## Recent experiments

| Study | Change | What to inspect |
|---|---|---|
| [2G.4](experiments/djepa2g4/README.md) | Learned choice to step away from siblings when food is scarce | Feeding, spacing and survival versus 2G.3 |
| [2G.3](experiments/djepa2g3/README.md) | Movement grows from 5 to 30 feet per six-second turn | Survival through age 200, distance from hatch point and sibling spacing |
| [2G.2](experiments/djepa2g2/README.md) | Juveniles cannot select mate-seeking, approach-mate or courtship goals | [Survival and maturity](experiments/djepa2g2/results/results.md) |
| [2G.1](experiments/djepa2g1/README.md) | Fixed rat burrows and cricket nests | [Spatial concentration and web placement](experiments/djepa2g1/results/results.md) |
| [2F](experiments/djepa2f/README.md) | One opportunity bite per spider per round | Stationary attacks as prey or couriers leave reach |
| [2A](experiments/djepa2a/README.md) through [2E](experiments/djepa2e/README.md) | Physical silk, connected webs, trapping, reproduction and juvenile reserves | How ecological rules shape colony size |

The 2G.2 mask eliminated juvenile reproductive choices. Pooled survival to
age 200 fell from 36.75% to 33.28% in those trials. The 2G.3 comparison keeps
that mask in both arms and isolates the age-based movement change. The
allowance grows by 0.125 feet per turn. Roaming uses at most half. The
usual five-foot roam and ten-foot chase already fit at age 40.

In 2G.3, ten-turn-old spiderlings averaged **26.44 ft** from their hatch
points, down from 36.26 ft. Siblings were also closer to each other.
By age 100 the spacing difference was under a foot. Survival through age
200 was 32.54% versus 33.28% in 2G.2. These ten seeds suggest slower early
dispersal without a clear survival benefit.

In [2G.4](experiments/djepa2g4/results/results.md), surviving siblings averaged
43.35 ft apart at age 200 versus 41.14 ft in 2G.3. Survival rose in A and C
but fell in B. Pooled survival was 32.29% versus 32.54%. The learned step
remains experimental.

## How the spiders decide

The [RL-1 lifecycle network](experiments/rl1/README.md) encodes 152 inputs
and uses a GRU with 64 hidden units to score nine goals. Each spider chooses
among allowable goals and uses a separate learned pursuit motor plus local
movement rules. The silk rule can take priority after feeding. A large group
can converge on the same target without an explicit group command.

The active viewer uses frozen [RL-1](models/rl1/) and
[original-v4](models/original-v4/) checkpoints. A frozen [dispersal model](experiments/djepa2g4/model.json)
can replace a juvenile move or wait with a step away from siblings.
No online training occurs.
[Predictive representation learning](experiments/djepa1/README.md) and
[one-step planning](experiments/JEPA_PLANNING.md) are separate experiments.
See the [integration plan](DRIFTMOOR_INTEGRATION.md) for the campaign boundary.

## Tests and reproduction

Use a fresh database for tests so local campaign state cannot change the fixtures.

```sh
DRIFTMOOR_WORLD_DB="$(mktemp -d)/world.sqlite3" python -m pytest -q tests experiments
```

For an optional full comparison, follow [the 2G.3 instructions](experiments/djepa2g3/README.md).
Each layout uses the same ten seeds for both treatments, with 1,000 turns per
run. The 60 runs are CPU-intensive. Lower the worker count on smaller machines.
Published CSVs and charts can be read directly without running the simulation.

The benchmark checks its engine revision and model hashes. The tested
dependencies are [Driftmoor a343848](https://github.com/jeffeastman-2/Driftmoor/commit/a343848097ffeda47ee4be141c5a1e3761b25a60)
and [LATN 0f4fc58](https://github.com/jeffeastman-2/layered-atn/commit/0f4fc58cb526565fe5a4635b086b872ec15e27b9).
If a dependency has moved on, fetch the tested commit before checking it out
in a fresh clone. Historical training runs may require other artifacts.
See [training notes](experiments/LEARNED_LIFECYCLE.md) and
[population baselines](experiments/POPULATION_BASELINE.md).
