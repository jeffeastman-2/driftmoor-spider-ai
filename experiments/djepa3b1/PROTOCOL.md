# dJEPA-3B.1 · Frozen hunt-level protocol

Freeze before sampling. Use reactive 3A.1 with seeds 63101–63120 crossed with A, B, C. Aim for one distinct decision per cavern. Do not select on any branch outcome. A no-offer case is logged and never replaced.

## Sampling

Rotate early, middle and late anchors across layouts. For seed index i starting at zero and layout index j starting at zero, bin = (i+j) mod 3. Anchors are 25 + 9i, 340 + 11i or 680 + 14i respectively. From turn 10, consider non-defensive hunts with visible rat or cricket, horizontal range 2–20 ft, hunger 0.10–0.90, no meal within 6 ft and a distinct 3B alternative. These are observable proxies for a contestable decision, not a guarantee of ambiguity. The sampler may identify species for stratification only. Use the first qualifying decision at or after the anchor through turn 990. If no such decision occurs, use a saved earlier candidate (first in each 50-turn block, keeping the last such block). End the search if no spiders or unhatched sacs remain. Report fallback, actual coverage and no-offer cases.

## Choices and score

Simulate the original command and 3B alternative under 20 matched planning draws (0–19). Use five further independent matched evaluation draws (20–24) for both actions, inaccessible during choice. The intervention lasts one action. Then use 3A.1 for the rest of a ten-turn forecast including the decision turn. Use only actions at or after the focal action. The short horizon tests direct hunting returns.

For each spider, F is cumulative food in adult-equivalent portions (divide consumed units by 0.25 if juvenile at the decision, otherwise 1). H is mean end-of-turn hunger over ten turns, counting dead spiders as fully hungry. U = 0.5 F + 0.5 (1 − H). No credit for killing without feeding. Report raw meal units and survival separately. The primary oracle maximizes expected focal U. The secondary colony oracle maximizes average U among spiders alive at the decision. Score each against fixed rules on its own objective. Ties within 1e-9 retain original.

Fixed rules are original, always alternative, longer approach (greater commanded movement after speed caps, stationary actions count zero, ties original), and immediate bite when offered, otherwise original. The placebo uses the same predictor with the action labels independently swapped with probability 1/2 per planning pair using a deterministic random stream seeded with 3100000 + 10 × seed + j. Use the same swaps for both objectives.

## Decision gate

Use mean held-out utility per hunt, averaging layouts within each seed then seeds equally. The best fixed rule is the highest of the four fixed means. For each objective bootstrap seed clusters 10,000 times (Python Random 310031), reselecting the strongest fixed rule on every resample. Require a positive lower 2.5th percentile of oracle minus the stronger of best fixed and placebo, at least 20 represented seeds and all layouts. No whole-cavern evaluation unless the gate passes. If passed, report eligible births, survivors through age 200, rates, total births and final adults for the winning oracle and fixed comparator. No claims of generalization from this pilot.
