# dJEPA-2C · Does trapping make spinning silk worthwhile?

Eight conditions, ten paired seeds and 1,000 six-second rounds per trial.
All use the same two founders at 80% hunger, the published frozen RL-1 goal
policy, the v4 pursuit network and the same Level 2 scene. There is no policy
training, reward change or Driftmoor source change.

| Group | Rat and cricket replacement after death | Silk |
|---|---|---|
| A | End of the same round | Ordinary |
| B | After 20 additional rounds | Ordinary |
| C | End of the same round | Entangling |
| D | After 20 additional rounds | Entangling |

Each group runs with construction **off** and **on**. Both start with the
same three authored sheets subject to movement damage and natural decay. All
sensing requires actual silk contact for web signals. Off disables new silk,
and on uses the identical [2A single-sheet teacher](../djepa2a/teacher.py)
throughout. The previous feeding, mating, starvation and reproduction rules
remain in force. No construction bonus is awarded. Group A should reproduce
the 2A physical controls B and C.

## Ultra results

Each arrow compares construction off → on across ten matched seeds. Late
population averages the total living across ten caverns over turns 801–1,000.

| Group | Established | Final population | Late population | Captures | Shadowbeast nutrition with building |
|---|---:|---:|---:|---:|---:|
| A | 8 → 9 | 364 → 390 | 395.9 → 427.9 | 0 → 0 | 69.9% |
| B | 6 → 7 | 251 → 238 | 285.2 → 244.3 | 0 → 0 | 83.0% |
| C | 7 → 8 | 293 → 385 | 283.9 → 386.0 | 56 → 716 | 70.1% |
| D | 8 → 7 | 330 → 322 | 389.9 → 369.2 | 53 → 331 | 84.9% |

The largest improvement was C, where building raised the late population
on six seeds and left one tied. The total difference stayed positive after
dropping any one pair. Yet C-on still trailed A-on. The relative benefit
arose partly because C-off performed poorly. With delayed prey, the D-on
late population beat D-off in six caverns but fell sharply on seeds 691
and 761. Retest on fresh seeds before selecting a policy.

In C-on and D-on respectively, 140 and 105 captures ended in spider kills
while held, accounting for 1.60% and 1.16% of total nutrition. Delaying
small prey made the spiders more reliant on immediately renewable
shadowbeasts. A next control could vary shadowbeast replacement separately.

## Treatments

There are four prey lineages, two rats and two crickets. In B and D each
lineage must wait 20 rounds (two game minutes) to replace a dead member.
The clock starts at death, independently of corpse consumption. Replacements
spawn at random valid positions as in A and C. Food value is unchanged.
The shadowbeast continues to respawn immediately in every condition. A rat
supplies 0.5 hunger units, a cricket 0.2 and a shadowbeast 2.5. Nutrition
in the report is what spiders consume, excluding any uneaten remainder.

The parameters below are experimental choices. In C and D the actual legal
movement segment is checked in spatial order. Only rats and crickets can be
caught. First contact includes spawning inside a web and attempting to move.
A successful roll stops the animal 1% into the intersecting segment. Each
subsequent movement action is spent struggling until an escape, web break
or death. Only the distance actually travelled causes ordinary trampling.
The escape turn itself is spent struggling. Exiting and re-entering a sheet
is required for another capture roll on it.

| Animal | Capture per entry | Escape per struggle | Damage per struggle |
|---|---:|---:|---:|
| Cricket | 80% | 20% | 0.5 HP |
| Rat | 45% | 40% | 1 HP |

The trap RNG has its own seed stream. Held animals remain physical contacts on
the connected network. A struggling flag is exposed on those contacts. The
frozen actor has no new input weights for that flag. Silk never automatically
kills prey or deposits food. The spider must attack, wrap and feed as usual.
When a held animal is killed by a spider, its subsequent consumption is
attributed to that capture, even if other spiders share the meal. The metric
excludes kills after escape and cannot tell us whether the kill would have
happened without silk.

## Reading the results

- [Eight-arm summary](results/summary.csv) pools counts over ten caverns.
  Established means more than two survivors at turn 1,000. The main outcome
  is the sum of the ten mean populations over turns 801–1,000. Divide by 10
  for the mean per cavern. The final snapshot is reported separately.
- [Paired effects](results/paired.csv) score on minus off at the same seed.
  [Contrasts](results/effects.csv) include C minus A and D minus B, measuring
  how adding traps changes the building advantage under each food condition.
  The leave-one-out range drops each seed in turn. These are descriptive
  results on ten reused seeds, not independent observations per turn.
- [Trial records](results/trials.csv) include entanglements by species and
  sheet origin. Multiple captures of the same animal count separately. The
  held-food percentage uses all consumed nutrition as its denominator.
  The prey density is the average number of live rats and crickets at the
  end of each round, including rounds after spiders go extinct.
- [Population traces](results/population.csv) · [Population plot](results/comparison.png)
  · [Diet and paired differences](results/diagnostics.png) · [Manifest](results/manifest.json).

## Reproduction

Use the spider research environment with the sibling Driftmoor checkout and
LATN. The runner creates a private database in a fresh output folder. Use
the engine revision and checkpoints in the manifest. The viewer uses a new
isolated database per invocation.

```sh
export DRIFTMOOR_ROOT="$HOME/Python/Driftmoor"
python -m pytest -q tests experiments
python -m experiments.djepa2c.run --workers 22
python -m experiments.djepa2c.report
python -m experiments.djepa2a.view --ecology D-on --seed 647 --port 8084
```

For a repeat use a fresh runner `--out` directory and supply that path as
`--runs` to the report, with `--results` pointing to a separate destination.
The report checks all 80 trial summaries, capture accounting, and the 2A
reference statistics including both aggregate 1,000-point trajectories.

Use **All creatures** in the viewer to see individual capture and escape events.
The viewer-only `--routes` switch enables recurring visits between birth sites
and feeding patches, while retaining normal flight when threatened.
This option was excluded from the 80 runs to separate predictability from
the replacement delay.

## Periodic shadowbeasts (follow-up profile)

The default silk viewer now uses immediate rat and cricket replacement,
physical trapping, single-sheet building and periodic messengers. Run
`python -m experiments.djepa2a.view --messengers 100 --port 8084`.
The number is the dispatch interval in six-second rounds. Explicit
`--strategy` and `--ecology` options retain the historical experiments.

In the messenger profile both founders start at 50% hunger. Hatchlings and
the original eight benchmark conditions retain 80% starting hunger.

The first courier leaves the Gate of Two Peoples on round 1, travelling
toward the Broken Lift through the Receiving Floor. Starting on round 101,
each new courier reverses the previous route. The courier travels up to 30 ft
per round through the ordinary movement and web damage rules. A surviving
courier exits at the destination. A killed courier remains edible but cannot
trigger an early dispatch. A missed dispatch while the route is occupied
is skipped. Delivery is a simulator event with no dialogue or quest effects.

For the four immediate-prey conditions with scheduled couriers, use
`python -m experiments.djepa2c.messengers --workers 10`. This writes to
`runs-messengers` separately from the original eight-arm benchmark.
