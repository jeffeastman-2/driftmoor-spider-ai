# dJEPA-4A.2 · Parallel body-fixed vision

Build once per machine and after changes to the native source. From the repo root with the project environment and a C++17 compiler (Apple Command Line Tools on macOS), run

```sh
python -m spider_sim.retina_batch
python -m pytest -q experiments/djepa4a2 experiments/djepa4a/test_retina.py
```

The build is local, architecture-specific and source-hashed in an ignored cache. A missing build or sloped or explicitly stacked geometry falls back to scalar Python for ordinary views. Packed output requires supported geometry and the native build. The 4A spectator remains at its original resolution. The controller receives no new inputs.

```python
from spider_sim.retina import capture
from spider_sim.retina_batch import render_batch

world = run.world
frame = capture(world, run.visible_positions())
actors = sorted(set(world.spiders) & world.active)
views = render_batch(world.geometry, frame, actors, workers=8)
buffers = render_batch(world.geometry, frame, actors, packed=True)
```

Choose either output. Both follow actor order. Packed output contains double depth, byte silk and three gravity values per actor. Each depth or silk block contains 4,500 row-major samples, forward 30 × 90 then rear 20 × 90. No identity labels. The ordinary output also provides angles, heading and range. Existing single-view calls to render_grid with step 2 now use the compiled renderer if available. Pass native=False for the original.

The native call releases the Python GIL. Threads take whole spiders dynamically, reading one frozen frame and writing disjoint output slices. Worker count defaults to the smaller of CPU count and actor count. Limit it if other processes are running. Do not parallelize sequential ecology decisions or substitute end-of-turn images for decision-time observations. Each batch must share one observation time.

## M3 Ultra results

28 CPU cores, CPython 3.12.13, Apple clang 21. Median wall milliseconds for a complete batch after one warm-up, five timed trials per configuration in randomized order. Includes input packing, native thread launch, tracing, gravity and output conversion. Excludes simulation, snapshot creation, file I/O and training.

| Frame | Living spiders | All-zero depth | Ordinary 1 worker | Ordinary max | Packed max |
|---|---:|---:|---:|---:|---:|
| B turn 1 | 2 | 0 | 2.52 | 1.63 | 1.25 |
| B turn 76 | 18 | 0 | 20.92 | 3.81 | 1.59 |
| B turn 328 | 98 | 26 | 131.07 | 20.94 | 7.90 |
| B turn 329 | 130 | 24 | 221.73 | 30.01 | 11.69 |
| B turn 385 | 269 | 215 | 265.94 | 53.35 | 14.61 |
| Synthetic spread | 256 | 11 | 710.29 | 73.70 | 36.48 |

In B seed 85104, 215 of 269 eye origins at turn 385 were inside another body box. The original renderer returns zero along every ray there. The optimized renderer skips those traces and preserves the zeros. A separate synthetic fixture distributes 256 nonoverlapping adult bodies on a five-foot lattice with varied heading and pitch and the 33 turn-385 webs. Eleven views still returned zero at terrain boundaries. This fixture avoids overstating throughput from body overlaps. Inspect the frequency of uninformative frames before training.

[Single-view timings](single.csv) compare matched Python and native wall time for one nonzero view per frame, median of three after one warm-up, 148–195× faster. [Batch timings](timings.csv) include a worker sweep. The scalar_cpu_ms column sums Python CPU time from independent reference processes and is not elapsed batch time. For 256 spread spiders, ordinary native parallelism alone yielded 9.6× and packed parallelism 18.5× over their respective one-worker implementations. No M4 measurements yet.

Checked all 773 views against the scalar implementation at each tested worker count. Ordinary dictionaries compared equal. Packed depth and silk matched byte for byte, gravity exactly. No floating point tolerance. The 100-turn 3A.1 replay also matched. This is empirical agreement on tested scenes and hardware.

## Reproduction

Use a new temporary folder. Only read trusted, locally generated pickle files. The reference step uses 12 processes and reuses existing reference files in that folder.

```sh
folder=$(mktemp -d)
python -m experiments.djepa4a2.frames "$folder"
python -m experiments.djepa4a2.spread "$folder"
python -m experiments.djepa4a2.reference "$folder"
python -m experiments.djepa4a2.single "$folder"
python -m experiments.djepa4a2.bench "$folder"
```
