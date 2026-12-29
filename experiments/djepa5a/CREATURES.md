# Creatures for a later test

Nothing here has been added to the game. This is a check of what the engine already
has, so Jeff can choose. In each trial the two rats on Level 4 became the species,
and v3 drove the whole spider colony for 200 turns, six seeds each, layout A.
Numbers are means per run for the colony. Reproduce with `python -m experiments.djepa5a.creatures`.

**What already works for any creature:** v3 and the bite, wrap and feed actions do
not depend on species. A bitten-to-death creature becomes food worth its body volume
÷ 10 (from 0.2 to 3 meals; rats and crickets have set values).

**What does not:** only one basic weapon attack is resolved. In these trials snake
poison did no damage, and flight, climbing and webs are not simulated. Movement is flat.
Factories recognise only rats and crickets, so other species need new factory code.

## As prey (they wander, flee much larger bodies and never bite)

| Creature | Body, ft (wide, deep, tall) | HP | Food each | Kills by spiders | Note |
|---|---|---:|---:|---:|---|
| Cave rat, for comparison | 0.5 × 1 × 0.5 | 4 | 0.5 | 8.7 | |
| Rattlesnake | 1 × 1 × 0.5 | 2 | 0.2 | 5.0 | Easy kill, small meal |
| Giant lizard, roaming | 3 × 6 × 2 | 19 | 3.0 | 1.5 | Big, too large to flee |
| Wolf | 1.25 × 4 × 2.75 | 11 | 1.4 | 3.2 | |
| Darkmantle | 2 × 2 × 3 | 22 | 1.2 | 3.5 | |
| Spider swarm | 4 × 4 × 0.5 | 22 | 0.8 | 2.2 | Most bites at it fail |

## As threats (they hunt the spiders)

| Creature | Damage to spiders | Spiders killed | Founders alive at the end, of 2 |
|---|---:|---:|---:|
| Rattlesnake | 125 | 0.8 | 1.5 |
| Shadowbeast | 216 | 1.8 | 1.3 |
| Darkmantle | 213 | 4.3 | 1.2 |
| Giant lizard | 260 | 1.0 | 1.0 |
| Wolf | 200 | 6.2 | 0.8 |
| Dire wolf | 118 | 1.5 | 0.3 |
| Will-o'-wisp | 61 | 1.3 | 0.3 |
| Spider swarm | 218 | 3.5 | 0.2 |
| Giant boar | 154 | 1.8 | 0.2 |
| Brown bear | 157 | 1.7 | 0.2 |

Lower damage in the last rows partly reflects that few founders lived to be bitten.

## Recommendation

1. **Rattlesnake**, as small prey that bites back. It suits caves, and v3 copes.
2. **Free-roaming giant lizard**, as large prey. Today's lizards are chained within 5 ft.
3. **Shadowbeast**, as the first real threat. It already crosses the cavern as a courier.

Leave out dire wolf, boar, bear, swarm and wisp for now. They nearly wipe out the founders.
Goblins, drow, bandits, armor and scarecrows were not tried; neither were the giant eagle and horse.
