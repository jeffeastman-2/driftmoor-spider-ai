# Does the brain's memory already track recent attacks? Fixed before looking

The cheap check before the body-chemistry test (see `VISUAL_BRAIN.md`). If the memory already holds what the
chemistry levels would tell it, the levels may add nothing. Nothing is trained except simple linear readouts.

**Brains.** The three current ones, `results/monitor/monitor-1..3.pt`. Their memory is 160 numbers, carried from turn to turn.

**Runs.** Development rooms g31–g33 and w31–w33, with snakes and the hunting lizard, layouts A, B and C, seeds 98501–98504,
200 turns: 72 episodes per brain. No unseen test rooms are used.

**Readout.** The target is an attack level that jumps to 1 when the spider is bitten and halves every 6 turns, like the "recent
danger" level in the developer's design but without the health term, which the spider senses anyway. Only turns with no
bite right now count. A linear readout (ridge) is fitted on five sets of rooms and scored on the sixth, in turn, separately
for each brain. Score is R², where 1 is perfect and 0 is no better than a constant. Intervals resample whole episodes. Inputs compared:

- `senses`: the 54 current senses, which include health.
- `memory`: the brain's memory after this turn.
- `random memory`: the memory of an untrained brain of the same shape, fed the same senses and view.

**Answer.** *Yes* if `memory` reaches 0.5 and beats `senses` by 0.2 with an interval above zero. *No* if it is below 0.2 or does not
beat `senses`. Anything else is *partly*. The developer's four levels, computed as written there, are read out the same way
and reported, as is how well "bitten exactly k turns ago" can be told for k from 1 to 20.

**Does it use it?** Being readable is not being used.

1. *Erased bites.* For every bite with no other bite in the next 10 turns, the same recorded turns are replayed with that one
   feeling of being hurt erased, health left alone. Reported: how often the chosen action differs 0 to 10 turns later.
2. *No feeling of being hurt.* The same brains play with the hurt sense silenced throughout, then with health also held at
   full. Reported: food hunted, bites and survival against normal play, development rooms, seeds 98601–98610.

These two are reported, with no pass mark.
