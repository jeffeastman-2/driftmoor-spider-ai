# Unseen rooms: Level 4, fixed before running it

- **Question:** does the visual brain still hunt by sight in rooms it has never been in?
- **Rooms:** the authored Level 4 map, flat, 8 rooms, about 38% of Level 2's floor area.
  `places.py` adds starting places, factories and courier stops. Level 2's props and
  authored webs are left out.
- **Unchanged:** residents, bodies, rules, 4A.4 solid torsos and prey. Only rats and
  crickets, four at a time, as on Level 2. Layout A replaces dead prey at random, B at
  7 factories, C at 14.
- **Brains:** `results/visual.pt` and `results/blind.pt`, with no further training. They have never been run
  on Level 4. Only v3 was used to check the adapter (development seeds 99001 and 99011).
- **Episodes:** seeds 87501–87520, layouts A, B and C, 200 turns. One spider is swapped.
- **Arms:** `v3`, `coach` (v3 told only about creatures its retina can see), `visual`, `blind`.
- **Primary measure:** food eaten, `visual` minus `blind`, paired by episode. Pass if the
  95% interval, resampling whole seeds, stays above zero.
- **Also reported:** feeding rate, bites, kills, survival, layouts separately, and the
  visual brain's share of v3's food next to the same share on Level 2 (35%).
- **Limits known in advance:** the rooms are smaller with the same number of prey, so
  prey is denser and food totals are not comparable between levels. One new map and one
  training run per arm. The floor is flat, so this says nothing about slopes.
