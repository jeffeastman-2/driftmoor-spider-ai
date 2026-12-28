# dJEPA-3C · Predicting the individual hunting oracle

The oracle chose the alternative in 25/60 hunts. Its two ten-draw halves agreed in 46/60. The full planning estimate tied in 14 hunts, which retain the original action.

The combined linear probe is primary. Its one-sided seed permutation p-value for above-chance balanced accuracy is 0.0168 (5,000 refits). Each test fold holds out all three layouts for one seed. Balanced accuracy gives equal weight to recall for each choice. Utility uses the five independent 3B.1 evaluation pairs.

| Rule or probe | Correct | Balanced accuracy | Original recall | Alternative recall | Utility |
|---|---:|---:|---:|---:|---:|
| original | 35/60 | 50.0% | 100.0% | 0.0% | 0.353113 |
| alternative | 25/60 | 50.0% | 0.0% | 100.0% | 0.356186 |
| longer | 22/60 | 42.9% | 5.7% | 80.0% | 0.355378 |
| bite | 36/60 | 52.0% | 100.0% | 4.0% | 0.353480 |
| placebo | 40/60 | 64.6% | 77.1% | 52.0% | 0.356527 |
| oracle | 60/60 | 100.0% | 100.0% | 100.0% | 0.362285 |
| linear commands | 37/60 | 59.1% | 74.3% | 44.0% | 0.353899 |
| linear senses | 37/60 | 59.1% | 74.3% | 44.0% | 0.356244 |
| linear memory | 39/60 | 62.6% | 77.1% | 48.0% | 0.356135 |
| linear senses+lifecycle | 39/60 | 63.1% | 74.3% | 52.0% | 0.355381 |
| linear senses+pursuit | 38/60 | 61.1% | 74.3% | 48.0% | 0.355348 |
| linear combined | 40/60 | 65.1% | 74.3% | 56.0% | 0.356568 |
| Gaussian commands | 39/60 | 62.0% | 80.0% | 44.0% | 0.354332 |
| Gaussian senses | 39/60 | 60.9% | 85.7% | 36.0% | 0.352132 |
| Gaussian memory | 40/60 | 64.0% | 80.0% | 48.0% | 0.355752 |
| Gaussian senses+lifecycle | 36/60 | 57.1% | 74.3% | 40.0% | 0.352964 |
| Gaussian senses+pursuit | 38/60 | 60.6% | 77.1% | 44.0% | 0.356048 |
| Gaussian combined | 38/60 | 60.0% | 80.0% | 40.0% | 0.353818 |

## Combined linear probe minus reference

95% paired seed bootstrap intervals condition on the fitted predictions. The contrasts are exploratory. Balanced accuracy differences are percentage points.

| Reference | Balanced accuracy difference [95% interval] | Utility difference [95% interval] |
|---|---:|---:|
| linear senses | +6.00 [-3.12, +15.95] | +0.000324 [-0.007179, +0.007319] |
| linear commands | +6.00 [-7.58, +18.90] | +0.002670 [-0.002656, +0.009036] |
| linear memory | +2.57 [-2.63, +8.73] | +0.000433 [-0.000500, +0.001800] |
| original | +15.14 [+5.12, +23.75] | +0.003455 [-0.002466, +0.009981] |
| alternative | +15.14 [+5.12, +23.75] | +0.000382 [-0.007127, +0.006983] |
| longer | +22.29 [+9.03, +34.15] | +0.001190 [-0.006547, +0.008175] |
| placebo | +0.57 [-14.49, +15.18] | +0.000042 [-0.007716, +0.005718] |
| oracle | -34.86 [-44.88, -26.25] | -0.005717 [-0.012391, -0.000859] |

All probes include the proposed action pair. Memory includes both post-proposal GRUs. The oracle row defines the agreement target. Its utility is measured independently. A null result cannot distinguish insufficient information from label noise, limited data or estimator error.

[Protocol](../PROTOCOL.md) · [Predictions by hunt](predictions.csv) · [Models](models.csv) · [Paired comparisons](comparisons.csv)

## Exploratory tie check

Scores below use the original out-of-fold predictions. No probe was refit. A tie means a planning margin within 1e-9 of zero. Of the tied cases, 13 had no action difference in any of the 20 draws.

| Rule | Correct on ties | Correct on non-ties | Non-tie balanced accuracy |
|---|---:|---:|---:|
| linear combined | 10/14 | 30/46 | 66.1% |
| linear senses | 10/14 | 27/46 | 60.1% |
| placebo | 14/14 | 26/46 | 57.0% |
| longer | 1/14 | 21/46 | 42.4% |
| original | 14/14 | 21/46 | 50.0% |
