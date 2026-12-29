# dJEPA-4A · Passive vision

Run `python3 -m experiments.djepa4a.view B --seed 691 --port 8104` from the repository root. Choose A, B or C for the 3A.1 factory layout. Open [the spectator](http://127.0.0.1:8104/?view=mature). Click a living spider or use **Follow spider**. Scrub the turn slider to replay the stored poses. Collapse **Spider’s eye** to free map space.

- 95 forward and 27 rear depth samples. The origin is the body center at half height. Rays follow heading, pitch and roll. Columns sweep clockwise from left to right in front and from the right flank through directly behind to the left flank in back. Rows go from high to low. Hover for angles and range.
- Brighter means nearer. The maximum represents no nearer hit within the ambient range or 30 ft, whichever is greater. An overlapping body can give zero. A small creature can fall between rays.
- Oriented creature boxes, including remaining carcasses, occlude farther surfaces. The Level 2 cavern uses polygon walls and obstacles with flat floor and ceiling intervals. Items with only a size estimate, including egg sacs, have no box. Gold marks an intact web volume before the first solid surface. Silk is transparent and this annotation is separate from depth.
- The viewer stores poses and web bounds at each published turn in memory for the current episode. Only the requested spider is rendered. The 3A.1 policies never receive these samples. For headless use see `spider_sim.retina.capture` and `render`. No CNN is trained here.

Enable **Identify objects** for category colors and a legend. Hover in either mode for the first solid surface name and distance. The HTTP spectator alone adds these labels. They are absent from the public sensor output and policy inputs.
