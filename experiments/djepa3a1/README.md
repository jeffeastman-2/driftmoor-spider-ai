# dJEPA-3A.1 · Prey can emerge under a waiting spider

[Revised baseline](results/baseline.md) · [Oracle comparison](results/results.md) · [Matched seeds](results/baseline.csv)

Use the **reactive** arm as the reference for hunting experiments. It runs
the 2G.3 goal, pursuit and growth policies with one rule change. Replacement
rats and crickets ignore creature clearance. The entire sampled footprint
still has to pass the existing room and obstacle checks. Factory births
remain within four feet of the selected species-specific site. Random floor
placement in A uses the same geometry checks as before. The rule does not
apply to founder placement, hatchlings, couriers or ordinary movement.

From the project root after [setup](../../README.md#setup), launch the viewer.

```sh
python -m experiments.djepa3a1.view B --seed 53003 --port 8098
```

Open the [mature-only view](http://localhost:8098/?view=mature). The
spectator runs the reactive baseline. It displays the entire colony on
the map. Select A for random placement, B for seven sites or C for fourteen.

## Reproduction

The runner starts at turn zero using the [3A pilot protocol](../djepa3a/PROTOCOL.md)
and seeds 53001–53005. Each layout has one baseline and two sparse oracle
arms. Identical choices reuse a continuation. A new hatch checkpoint is
created because replacement rules can change the world before the first
brood. The world flag survives restore and decision forks. Prior experiments
retain their original spawning behavior.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=experiments/djepa3a1/runs-new
python -m experiments.djepa3a1.run --workers 10 --out "$out"
python -m experiments.djepa3a1.report --root "$out" --out "$out/report"
```

The report checks the scoring protocol digest, recomputes both oracle choices
and joins the revised reactive arm to the original 3A baseline by layout
and seed. The primary outcome is survival through age 200 for hatchlings
born by turn 800. The pooled rate weights each hatchling equally. Paired
changes weight each seed equally after averaging its eligible layouts.
A cavern without a hatch is retained but has no juvenile survival rate.

Prey replacement totals count completed replacements over 1,000 turns.
They do not measure the number killed immediately after emerging. This
pilot uses five seed clusters and does not establish how the effect will
generalize to new seeds.
