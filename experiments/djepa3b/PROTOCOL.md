# dJEPA-3B pilot protocol v1

Frozen before any 3B rollout. No score fitting, reselection or seed substitution.

## Cases and action

Use the 3A.1 ecology, frozen RL-1 and pursuit weights, seeds 53001–53005 crossed with layouts A/B/C. Start at turn zero and end at 1,000. No eligibility requirement on hatching. Select one decision per cavern in normal turn and actor order, turns 1–300, any age. Require a hunt goal, a visible non-spider pursuit target, no incoming damage and a move, wait or attack command. Skip web construction and defense.

Compare the proposed command with a single alternative on the same track. If the proposal is not an attack and horizontal distance is at most 5 ft, try an immediate bite. Otherwise move directly toward the visible target, closing to a 3 ft standoff, minimum 1 ft, maximum 10 ft and subject to normal speed caps. When already attacking, the alternative is this repositioning move. Skip equivalent moves within 5 degrees and 0.5 ft. No hidden reach or HP checks. All other actions, including follow-up pursuit, use 3A.1. No eligible opportunity means baseline in all arms. This tests attack timing and approach, not target selection.

## Scores

For each action run three paired 100-turn trajectories including the focal turn, using draw IDs 0, 1 and 2 independent of live rolls. Fix S as all living spiders at the decision. For each spider record cumulative meal units consumed since that decision (exclude earlier actors in that turn), hunger, survival, HP fraction and kills at turns 10, 25 and 100. Dead spiders have zero reserves and HP. Define R = 1 − hunger while alive and zero when dead.

Utility = 100 × alive at 100 + 2 × R10 + 3 × R25 + 5 × R100 + 5 × HP fraction at 100.
The survival and reserve terms carry over from 3A. The HP term prices injury during hunting. Consumption and kills are diagnostic to avoid rewarding an uneaten kill or counting food twice.

A uses the original command. B1 maximizes mean utility for the focal hunter across draws. B2 maximizes mean utility across S and draws, weighting each spider equally. Retain the original unless the alternative gains more than 1e-9. Both scores use identical forks. Execute chosen commands under live rolls. Reuse identical continuations.

## Endpoints

Primary comparison is B2 versus A in actual whole-cavern survival to age 200 among offspring hatched by turn 800. Average paired percentage-point differences equally over eligible layouts per seed and then equally over seeds. A missing denominator excludes only that pair from rates. Report no-hatch and unpaired cases, pooled counts, final adults and B1 versus A separately. Report actual focal food through turn 25 of the intervention, kills and survival through 100, and forecast draw disagreement. Compare every reactive replay with archived 3A.1 counts. Layout results are exploratory. Five reused seed clusters support a pilot only.
