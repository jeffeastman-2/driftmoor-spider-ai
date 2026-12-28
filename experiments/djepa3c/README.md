# dJEPA-3C · Can private observations predict the hunting oracle?

[Results](results/results.md) · [Frozen analysis](PROTOCOL.md) · [Out-of-fold predictions](results/predictions.csv)

The combined linear probe matched 40/60 actions with 65.1% balanced
accuracy. A seed-blocked permutation test gave p = 0.0168 against chance.
The memory increment over private senses was +6.0 percentage points
(95% interval −3.1 to +16.0). This sample leaves the added value of
memory uncertain. The Gaussian combined probe reached 60.0%.

Matching the preferred action did not reliably recover the oracle's
feeding advantage. The combined probe's held-out utility was 0.356568,
near placebo (0.356527) and longer approach (0.355378). The oracle
reached 0.362285. Accuracy weights each decision equally, including
ties. Utility gives larger consequences more weight.

In an exploratory check, the original predictions matched 30 of 46
non-tied decisions, versus 26 for placebo. Placebo matched all 14 ties.
Splitting the 20 planning draws into halves produced different labels
14 times. This is evidence of sampling variability, not a ceiling on
attainable accuracy.

## Inputs and limits

Every probe gets both commands (12 values). The 93 sensory features
summarize current body state, local clearance, private contacts, food,
visible target geometry and the static distance after each proposed step.
The 64 lifecycle and 48 pursuit GRU values are taken from the focal
spider after it proposes the command and before the engine executes it.
The proposal itself can reflect history. Comparing probes tests the
incremental signal of these states and cannot isolate historical memory
from current sensory encoding. A weak probe cannot identify missing
information in the spider's senses.

The 60 decisions reuse the 3B.1 sample. Every held-out seed's three
layouts are excluded together from fitting and normalization. The
original longer rule and the exact 3B.1 shuffled-action placebo are
scored using the same five evaluation pairs. The placebo still has
access to shuffled simulator outcomes, unlike the private probes.
Intervals resample the 20 seed clusters conditional on the predictions.
This offline study leaves the live controller unchanged.

## Reproduce

From the project root with NumPy installed, run
`python -m experiments.djepa3c.run`. The exported feature blocks and
3B.1 CSVs suffice. Seed and layout fields join records and define folds.
Only the four named numeric feature arrays enter the models. The
cross-validation operators map training labels to held-out scores, so
each permutation refits the linear probe without repeating matrix solves.

To regenerate features from your own trusted 3B.1 decision snapshots
in the default runs directory, use `python -m experiments.djepa3c.extract`
first. Snapshot extraction requires the simulator setup. The extractor
checks both proposed actions against the original case record.
