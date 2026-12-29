# dJEPA-3D · Predicting the outcome of a hunting action

[Protocol](PROTOCOL.md) · [Fresh-seed results](results/results.md) · [Policy comparisons](results/policies.csv) · [Action forecasts](results/errors.csv)

This offline model estimates the result of taking one proposed action and
then following the frozen reactive controller for the rest of a ten-turn
window. It predicts the probability of eating, expected consumption, mean
hunger and hunger at the end. It does not generate a sequence of future
world states. There is no change to the live spectator controller.

## Finding

The conditioned model had lower errors for expected consumption and
final hunger than its action-agnostic counterpart. The agnostic model
had lower errors for feeding probability and mean hunger. Keeping the
initial hunger value unchanged was strongest for mean hunger.

On 60 fresh hunts the conditioned policy scored 0.34035 versus 0.34169
for the shuffled placebo and 0.34672 for always taking the alternative.
The strongest-comparator gate failed. In an exploratory check, predicting
equal utility for both actions gave a smaller held-out difference error
than the learned model (0.05180 versus 0.05421). These results do not
support replacing the reactive policy.

## Data and models

The corpus combines 60 archived 3B.1 hunts with 439 new hunts sampled from
60 more caverns. The new cases take the first eligible decision in each of
eight windows covering turns 10–329. There are 283 adult and 216 juvenile
hunters in the combined training data. The older cases include later hunts.
Each archived decision has 25 paired draws and each new one has four.
The 499 hunts have equal training weight. Draws are averaged separately
per command. The 6,512 trajectories are correlated within hunts and seeds.

The 202 state features include current private senses, the two recurrent
states and maturity status. The conditioned network also receives the
candidate's eight command and path features. These include distance to the
target if it were stationary and the approach angle. The agnostic network
does not receive either candidate's features. Both share the same training
schedule and state features. Their GRU inputs are measured after a proposal
and before execution. This keeps the comparison conditional on the current
policy's proposal process.

Each five-member ensemble uses the architecture and loss in the frozen
protocol. A missing terminal hunger measurement in an archived example
contributes no terminal loss. The previous ten-turn mean is still available.
The standard deviations across ensemble members describe disagreement,
not calibrated predictive intervals.

Feeding probability is the chance of consuming any food during the window.
The expected food output is in adult-equivalent portions. Juvenile food
is multiplied by four using initial life stage. A dead spider contributes
full hunger for each remaining reading. The decision uses the mean of food
and satiety (one minus mean hunger). Both candidates are scored with the
same network. Identical predictions resolve to the original command.

## Reproduce

Use the project environment from [setup](../../README.md#setup) with PyTorch.
The saved predictions and compact outcome files support re-scoring without
launching a simulator.

```sh
python -m experiments.djepa3d.evaluate
```

To rebuild from the simulator, use the following commands in a separate
checkout to preserve the saved artifacts. The first command is expensive.
It can resume complete paired draws by rerunning with the same directory.
Use only trusted local decision snapshots. Each worker has a local database.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.djepa3d.corpus --workers 12
python -m experiments.djepa3d.data train
python -m experiments.djepa3d.model train
python -m experiments.djepa3d.data test
python -m experiments.djepa3d.model freeze
python -m experiments.djepa3d.evaluate --export
```

To refit with the saved input data, run the model commands in a separate
checkout. The evaluator checks hashes that tie recorded scores to the
weights and predictions used in this experiment. A retrain can produce
different checkpoint bytes. Preserve the original test outcomes and use
the same evaluation draw IDs for any new evaluation.

The [training file](train.json) and [test inputs](test.json) use the same
ordered state and action arrays. Only the training file contains labels.
The [predictions](predictions.json) contain each member group's means and
standard deviations in the order feeding probability, normalized food,
mean hunger, final hunger. Rows follow the test input order. Action 0 is
the original proposal and action 1 the alternative. The [evaluation
outcomes](outcomes.json) include the 20 paired planning draws for the
simulator and placebo, then the five paired scoring draws. The learned
models see none of those outcomes when choosing.
