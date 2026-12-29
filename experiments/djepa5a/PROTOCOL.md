# Milestone test, fixed before running it

- **Question:** does the visual brain find and eat prey because it can see?
- **World:** 4A.4 solid torsos, 200 turns, layouts A, B and C, seeds 87401–87420.
  These 60 caverns have not been used for recording, training, practice or debugging.
- **Spider:** the founding female. Every other spider stays v3.
- **Arms:** `v3` as it runs today. `coach`, which is v3 told only about creatures
  with a ray on them. `visual`, the full brain after its twelfth and last practice round (six of 90 caverns, then six of 240).
  `blind`, the same network, data and practice with its retina blanked.
- **Primary measure:** food eaten, `visual` minus `blind`, paired by cavern.
  Pass if the 95% interval, resampling whole seeds, stays above zero.
- **Also reported:** bites on prey, kills, caverns in which it ate, survival to
  turn 200, and the gap to `v3` and `coach`.
- **Limits known in advance:** one training run per arm. The visual spider does not
  mate, so v3 spends some turns on things it does not. Every seed and layout uses
  the same Level 2 map, so this tests unseen episodes, not unseen caverns.

*Amended before the test was run:* practice was extended from six rounds to twelve
because feeding on practice caverns was still rising. No test cavern had been opened.
