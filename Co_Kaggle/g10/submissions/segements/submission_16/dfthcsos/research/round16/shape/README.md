# Shape aspect ratio for the exact six-bit sparse forest

Test the same [Round 15 canonical forest recipe](../../round15/init/README.md) at five shapes, with 594–646 two-body rows, theoretical total channel capacity 304–320, fixed one-body words, two alternating support refits and six candidate anchors per group visit. The R27/B23/C12 control uses the recorded identical recipe (621 rows, capacity 324). The visits differ in count with R, so this is not a same-compute architecture sweep.

| R/B/C | Selected coordinate span | Exact E2 (Ha) | Exact J8 T/pass (Q128) | λeff=52 scenario cost | Budget at λeff=52 |
|--|--:|--:|--:|--:|--|
| [27/23/12](../../round15/init/forest.json), control | 226 | 3.561329 | 1179 | 109.541M | inside |
| [38/17/8](r38b17c8.json) | 241 | 4.281423 | 1210 | 109.570M | inside |
| [32/19/10](r32b19c10.json) | 211 | 4.330642 | 1156 | 108.114M | inside |
| [22/27/14](r22b27c14.json) | 212 | 3.321713 | 1193 | 109.600M | inside |
| [18/33/17](r18b33c17.json) | 221 | 2.872098 | 1175 | 121.314M | outside |
| [14/43/22](r14b43c22.json) | 215 | 2.617576 | 1185 | 122.148M | outside |

All five new circuits passed 81,920 padded dirty XOR/undo applications each. The wider groups capture chemistry at reasonably flat lookup cost, but the wider stack erases the projected resource gain. The two widest require λeff no greater than 47.945 or 47.618 respectively at their measured resources; neither demonstrates this λeff or passes chemistry. The inside-budget R22 fit lowers chemistry error by 6.73% vs this particular canonical control, but actually narrows the coordinate span. All five shapes miss the necessary 290 directions and the 0.020 Ha gate.

## What width buys

Group-local coefficients only connect two packed coordinates if some group contains both. The diagnostic reports the norm of the target on unavailable matrix entries, relaxing all PSD/channel constraints and allowing any matrix value on the covered entries. It conservatively counts even tiny nonzero decoded feature entries as supported, so those column counts are intentionally larger than the exact selected-coordinate span above. The uncovered error floor is **1.9873 Ha** for the control, **1.8744 Ha** for R22 and **1.5303 Ha** for R14. The extra residual norm from coordinate pairs present globally but absent together in any group decreases from **1.4949 Ha** in the control to **0.6872 Ha** in R14, even though its separate union-only floor increases. Narrower R32 and R38 have still larger group-support floors, 2.8330 and 2.4361 Ha. This makes coverage of *pairs* of packed coordinates a better additional search objective than simply making more groups or more unique directions. It is not a global impossibility result.

[Support gap receipt](support-receipt.json). Reproduce with the [Round 15 initializer setup](../../round15/init/README.md): run `bash run_shape_aspect.sh` with `R,S14,B6,OUT` set, check each emitted layout with `check_atlas.py`, and run `python atlas_support_gap.py "$S14" support-receipt.json` followed by the control and resulting five archives.
