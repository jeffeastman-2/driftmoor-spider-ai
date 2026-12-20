# Driftmoor spider research — when does thinking pay?

First inspect the spider simulator and trained dJEPA controller. Verify the GRU size, observation schema, training objective, predictor inputs and action selection. Discuss the smallest informative experiment before changing code. All dimensions below are proposals.

## Two time scales

Update persistent GRU memory once per world turn. Within that turn hold the world fixed and repeatedly apply one shared Transformer block to temporary working memory. Select and execute one action. Initially discard temporary state after acting so extra passes cannot accidentally advance the GRU or world clock.

Try eight 48-dimensional tokens for self, GRU memory, prey, threat, mate, water, shelter and action. Use only available percepts, mask missing entities and identify token roles. Four heads of width 12 and a 48→96→48 feed-forward network give 18,432 matrix weights excluding encoders, biases, normalization and output. Read action logits from the action token. Train for the loop counts tested.

## First experiment

Compare the existing controller, a parameter-matched MLP and one versus two or four passes. Hold observations, training budgets and evaluation seeds comparable. Start with zero thinking cost. Use paired runs with the same founding pair conditions. Earlier trials of ten 1,000-turn simulations suggested failure before first reproduction was important. Record first reproduction, extinction, offspring, survival, energy and wall time. Separate failure to establish from later population collapse. Increase replication before drawing conclusions.

If loops help, test eight passes and adaptive stopping by action stability or learned halting with a cap. Sweep energy cost per pass across food scarcity and predator risk. Compare adaptive and fixed depth at equal average computation. Log when extra passes change decisions. Distinguish trained behavior from inherited evolutionary change.

## Separate prediction experiment

Repeated attention alone does not simulate future turns. If the predictor supports action conditioning, compare possible next latent states for candidate actions using a trained evaluator. Validate one-step predictions before multi-step rollouts. Keep this separate from the depth experiment.

Background: https://arxiv.org/abs/2502.05171
