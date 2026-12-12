# The symbolic sliding frontier reconstructs legal layouts, but not the blind 11

**Stop: both equal-budget arms reached 9 of 11 at box side 3.9395.** The symbolic arm preserved more feasible partial layouts and produced a narrower nine-unit traceback. That traceback is all upright and is still wider than a 3×3 grid. The committed arm's nine-unit traceback includes two tilted squares. Neither arm reached the predeclared requirement of an independently verified 11-unit packing below 3.94, so **n38 was never started**. No target, donor or external coordinates were used.

| Bounded calibration | Child branches charged | Admitted terminal children, all depths | Best 8-unit side | Best 9-unit side | Legal 11 |
|---|---:|---:|---:|---:|---:|
| Keep joint x-envelope | 94,500 | 19,996 | 3.06450 | 3.09375 | no |
| Commit x at each birth | 94,500 | 12,292 | 3.93950 | 3.93950 | no |

The counts are states, not distinct geometric packings or statistically independent trials. All four saved tracebacks pass literal-decimal, pandas round-trip, and pandas-default v20. A separate 55-decimal interval check proves four-axis material separation on *all* pairs on all three transports. This is diagnostic performance, not a score gain (ordinary side 3 already fits 8 or 9).

## What the moving cut retains

Births use nondecreasing y; every physical square retains its ID until it expires. For each of six bearings {0, ±atan(7/24), ±atan(3/4), 45°}, y comes from wall supports h+j/32 or W−h−j/32 and from one/two vertical edge projections off either wall support. Heights are clipped and numerically deduplicated. There is no x-coordinate grid. For two fixed heights/bearings intersected by the active cut, slice their material Minkowski difference by the center-height difference; its forbidden x-difference interval is computed using the four true normals with a 3e−8 projection clearance. Branch on passing to the left or right. Double-based search is conservative in intent, not an exhaustive proof.

A difference-bound matrix stores lower bounds on x_j−x_i, including the origin and wall coordinates. A new birth extends the transitive closure or detects an infeasible cycle. Once a tile's maximum vertical reach cannot meet any future shape, eliminate its row and column *after* closure. Surviving IDs therefore keep their correlations. Each square counts once at birth; a tile crossing multiple heights is not counted again. To reconstruct, replay the full retained separation choices and read one joint lower-envelope x witness. No continuous polish follows. The comparator uses the same birth proposal generator, beam/ranking, cap and separating branches but chooses one feasible witness at birth: a fixed hash chooses left/right endpoint or midpoint (44%/44%/12%). The realized state paths and number of tested geometric birth proposals differ as the arms prune.

**Mechanism control.** The earlier square k sits between still-live a and b. After k expires, b−a≥2 remains. A prescribed a=1.2 and b=2.8 are individually allowed by the corresponding marginals but jointly impossible; a=.9 and b=3.1 are jointly feasible. The actual decoder checks both cases. The separate positive four-square CSV including k and a later entrant reconstructs and passes every parser and independent separation check. This fixture establishes correlation handling, not ability to discover a dense global packing.

## Budget and limits

Both arms had a 100,000-child / 120 CPU-second ceiling, whichever came first, plus the same frozen cumulative depth limits and beam size 128. A charged child is a completed left/right sign assignment or a branch pruned early by a proven-in-the-current-DBM incompatibility; an incomplete feasible prefix is not charged. Wall-time or the number of sorting and matrix operations is not the work unit. Both exhausted the depth-10 cumulative limit of 94,500 with zero legal children in that depth's 8,000 charged branches. Thus no parent survived to spend the final 5,500 reserved for depth 11. The symbolic and committed arms attempted 21,607 and 23,851 birth proposals respectively; first-run timings were approximately .10 and .07 CPU seconds. This is **not** absence of a tenth or eleventh in the full alphabet, let alone in all orientations/heights. No cap transfer, rerank or second seed was tried after seeing the outcome.

Reproduce from this directory, supplying the pinned evaluator directory:

    sh check.sh ../../../local_replay
    sh check.sh ../../../local_replay rebuild

The default rebuilds the C++ fixture and independently replays all saved CSVs and three transports. The optional second command also recompiles and reruns the two deterministic bounded searches, comparing their complete logs byte-for-byte; floating ordering may depend on compiler/platform. Receipt SHA-256: 146a169a3fe656da4abd9328ee61563aece810cf2957432f98e68b624157f293.
