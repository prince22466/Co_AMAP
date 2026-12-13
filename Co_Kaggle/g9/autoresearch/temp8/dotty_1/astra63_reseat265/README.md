# n265: repaid actual-support reset

No 265 or score offer. A genuine full extra upright position opens, but it costs an existing northern position. A matched comparison proves the loss is not a failure of a finite refill menu.

Only the owned, pinned S13 n264 positions were read. Both arms shift #172–175 to a flat row, retype #87/#91 as upright stops, and move #18 to a new x-face stop. The reset additionally raises #31/#32 by 0.937198 and inserts a whole upright tile between #175 and #31. The resulting raw geometry has three clashes: #79–87 (penetration .01755), #18–24 (.10116), #29–32 (.85121). The matched arm does not raise #31/#32 and has the first two clashes only. Finite negative/positive tilt and support-line substitutions produced legal 262 in both arms at side 16.772171456693926; a separate 264 reference reproduces the source.

| Arm | Held after also releasing #27/#28 | Returns below 8 | Returns from 8 to 11.2 | Returns above 11.2 | Verified total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched, #31/#32 unchanged | 252 | 3 | 4 | 3 | 262 |
| Reset, plus one actual seat | 253 | 3 | 4 | 2 | 262 |

These regional bounds come from conservative integer covering of the global center and bearing domains of the released tiles, not from the finite construction menu. Each retained role may move independently ±.0005 in x/y and rotate ±.0005 rad; all returns are unconstrained in position and angle. For each region, the replay cuts a slightly enlarged containing box into center and angle cells, uses eroded unit squares and exact separating-axis integer comparisons to eliminate impossible cells, and excludes the next larger clique of plausible returns. It counts every released position globally while ignoring cross-region conflicts (a relaxation). Upper bounds are attained here by the legal layouts. Only these two held charts are excluded, not arbitrary 265-square packing.

From Co_Kaggle/g9 in the draft branch:

    python -B -m autoresearch.temp8.dotty_1.astra63_reseat265.run

The portable replay independently reproduced all three CSVs and receipt byte for byte, using 6.33 CPU seconds / 222,616 KiB peak RSS with one worker. The receipt SHA-256 is `49b4d67daf0a01904c45d6d8f5aa87d702565afca43ed3a02c3c75ba8fd89f31`. All saved controls were checked against every pair and wall and all four pinned v20 parse paths. See the [companion load certificate](../astra63_rail265/README.md) for a wider motion scope and the small valid rotation control.
