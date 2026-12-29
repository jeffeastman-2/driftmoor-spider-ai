# Rats, crickets and color sight, fixed before training

Two questions: can the visual brain catch small moving prey in rooms it has never seen,
and does color and texture help it?

- **Brains:** three `color`, three `depth` and one `dark` (blind). All are the same size.
  `depth` gets zeros where `color` gets paint. Same recordings, practice episodes, room
  sets, steps and coach. They differ in training seed (1, 2, 3).
- **Lessons:** v3's recordings, then ten rounds of coached practice, 192 episodes each,
  in 16 sets of rooms: Levels 2 and 4, their mirror images and 12 generated ones. No
  lizards or goblin. The coach now steps back from prey underfoot, where the mouth
  cannot reach, and two new inner senses report a bite that was too close or too far.
- **Test:** Level 3, never used for training or practice by any brain. Chainworks is
  levelled. The automatic walls, which have no doors, and the story's web barrier are
  removed. 200 turns, seeds 87601–87620, layouts A, B and C. One spider is swapped.
- **Other arms:** `v3`, and `coach` (v3 told only about creatures its retina can see).
- **Measure:** food from rats and crickets only. Training seeds are averaged within an
  episode, and intervals resample whole test seeds.
- **Pass 1, it hunts by sight:** `color` minus `dark` stays above zero **and** `color`
  eats at least a quarter as much as `coach`. The second part is new, because Level 4
  showed that a bare "above zero" can hide a failure.
- **Pass 2, color helps:** `color` minus `depth` stays above zero, and the average `color`
  brain beats the average `depth` brain for at least two of the three training seeds.
- The final round is tested, whatever the practice scores. Generated rooms g31–g33 are for
  development checks and are reported as such.
- **Limits known in advance:** the colors are authored. Each species has its own, so this tests
  whether an easy visual cue to species helps, not whether the brain could tell species apart by
  subtler looks. Three training seeds
  give only a rough idea of training luck.

*Changed before any brain finished training:* Jeff chose one distinct color per species,
stored as creature data, in place of overlapping coats. All recordings and training restarted.

*Also changed before training:* the spider's mouth moved from the front of its bounding box,
at the leg tips, to the front of its torso (Jeff's decision). Reach is still 5 ft from the
mouth. Crickets are a rat's size, with food unchanged. All arms, v3 included, share this body.

*Changed before Level 3 was run:* the first practice run was stopped at round 7. After a bite the
body stays tipped forward, and the aiming code then sent the next bites into the floor, so brains
froze in front of prey. Bites now go to the nearest thing standing on the floor. All seven
brains restart practice from their first lessons. Final brains are checked in the spare rooms
(g31–g33) for faults in the code before Level 3 is used, and are not chosen or changed by score.
