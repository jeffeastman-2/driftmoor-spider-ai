# dJEPA-3A · Can a spiderling benefit from simulating a dispersal step?

[Protocol frozen before the pilot](PROTOCOL.md) · [Results](results/results.md) · [Per-draw estimates](results/choices.csv)

**Neither oracle improved juvenile survival in this pilot.** The primary
colony oracle was 3.14 percentage points below the 2G.3 baseline. The
individual oracle was 2.78 points below. These are averages of within-seed
paired changes. Only five seeds were tested.

| Layout | Individual change (pp) | Colony change (pp) |
|---|---:|---:|
| A · random | −4.62 | −4.62 |
| B · seven sites | +1.38 | −2.70 |
| C · fourteen sites | −4.67 | −2.48 |

The two scores chose different actions only on seed 53001 in B and C.
The individual oracle kept the original action both times. In B, the
colony oracle's departure changed survival from 73/160 to 75/256. In C
it changed survival from 63/272 to 71/208. The focal spider survived
under both actions in both caverns. These two examples give little
evidence for choosing one scoring rule over the other.

## What the pilot tested

Each oracle had one opportunity per cavern to replace the original
2G.3 command with one outward step. The first eligible member of the first
brood was selected by normal action order between turns 10 and 39 after
hatching. The [2G.4 offer](../djepa2g4/policy.py) uses visible sibling
competition and local clearance. The learned 2G.4 model is unused.

The [3A.0 simulator](../djepa3a0/README.md) supplied six trajectories per
decision. Three draw IDs were shared across the two actions and separated
from live randomness. Both oracles scored the same trajectories. One
continuation suffices when two controllers make the same decision because
every subsequent action follows 2G.3. The 45 arm records represent 15
matched caverns and seven additional outward continuations. One cavern
never hatched. All 14 others had a planning opportunity.

For each current juvenile, the score gives 100 points for surviving the
100-turn forecast and up to 10 for low hunger at 10, 25 and 100 turns.
B1 scores only the focal spider. B2 averages equally across the juvenile
cohort alive at the decision. The primary endpoint instead measures age-200
survival across all broods hatched by turn 800. This difference in horizon
and cohort may matter. The pilot does not isolate its effect.

Draws disagreed on the direction of the benefit for B2 in nine of 14
cases. A full engine fork still gives an uncertain estimate with three
samples. A useful next check is whether the ranking survives more draws
at the same decisions. Keep the hunting experiment separate.

## Factory exhaustion

The original B-53003 baseline stopped at turn 619 when the rat factory
sampler exhausted every permitted site. The 3A-only provider now defers
that replacement for a turn and retries within the existing sites. One
replacement was deferred in the baseline and none after departure.
The other 14 cases completed without this condition. The frozen scores,
sampling budget and seed list stayed unchanged. Omitting B-53003 gives
−3.70 points for B2 and −3.34 for B1.

## Reproduce

From the repository root after [setup](../../README.md#setup), use a
fresh output directory. Workers run in separate processes with per-case
databases. Use normal Python with assertions enabled.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=experiments/djepa3a/runs-new
python -m experiments.djepa3a.run --workers 10 --out "$out"
python -m experiments.djepa3a.report --root "$out" --out "$out/report"
```

The runner verifies the protocol checksum before starting. The reporter
recomputes the two forecast scores from individual measurements, checks
the choices and summarizes the paired outcomes. The [audit file](results/audit.json)
contains per-spider readings and the protocol digest. The [trial CSV](results/trials.csv)
contains age-200 counts and adult totals. The [forecast CSV](results/forecasts.csv)
contains food, hunger and survival at each reading. Score columns refer
to the complete forecast and repeat at each reading.
