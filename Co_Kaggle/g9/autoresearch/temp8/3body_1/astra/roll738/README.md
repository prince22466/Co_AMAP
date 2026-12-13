# n738: two unequal rooms supply the full count, but the staircase rolls back

**No score gain.** Four full-count assemblies were accepted at **27.7071075824** on all three v20 paths. They are 0.03406638 wider than the scalar incumbent 27.673041202482. In the 27.672 test square, every counter-roll had larger peak violation than its matching no-roll control. None of the eight compressed states is legal. The gate failed, so there was **no final refit** or submission.

## Actual geometry before fitting

Board registration `32e310b3`; source groups 148 and 149 only, from the owned S13 CSV. No n738 reference poses were read. Both source groups and the four fresh assemblies passed the pinned literal, pandas round-trip, and pandas default routes with a 1+3×10⁻⁸ center guard. See [inventory](out/inventory.json).

- Lower left: n149, width 12.7071067812. Its diagonal train has **15** tilted tiles and **11 distinct upright tip contacts on each flank**. Every counted vertex touches the finite face segment, not a supporting line beyond its end. Train pitch differs from 1 by <4×10⁻¹⁵.
- Upper right: n148, width 12.6568542495. With side 15+12.7071067812 each of the other corners fits an upright 15×15 bank. Omit the inward 3×3 corner of just one bank to avoid the banks colliding: 149+148+225+216 = **738**.
- First seed digit: 0 means train along (1,1), up toward the junction; 1 reflects x, giving (1,−1). Second digit: 0 removes the northwest bank's inner corner, 1 the southeast bank's. For tangent (1,s)/√2, take normal (−s,1)/√2. In mask 0 the positive-normal flank turns counterclockwise and the negative flank clockwise. Mask 1 reverses both. Each no-roll control uses the identical mount and cut.

## What was driven, what was allowed to relax

For each roll amount in 4°, 8°, 12°, 16°, drive both flanks at opposite signed angles about their centers. Propagate ¾, ½ and ¼ of that angle into the next three outward, face-adjacent upright layers. The comparison arm sets the same layers to their initial bearings. Both arms approach 27.672 from the guarded seed side with fraction (1−cos θ)/(1−cos 16°) of the contraction at each stage. The control uses that same box schedule even though its drive is zero.

Each stage uses a center-displacement LP with explicit slack, then 120 true-square SAT loss calls with weak angular anchoring and 165 without. The LP makes no claim to a legal solution. Both arms used identical budgets. The physical screen measures the larger of pair penetration and wall excess after release.

| Seed | 16° drive, before center relief | Roll after release | No-roll after release | No-roll overlapping pairs |
|---|---:|---:|---:|---:|
| 00 | 0.101695 | 0.009236 | **0.002087** | 1,417 |
| 01 | 0.105367 | **0.008409** | 0.002109 | 1,372 |
| 10 | 0.113006 | 0.019350 | 0.002230 | 1,247 |
| 11 | 0.111958 | 0.014554 | 0.002348 | 1,270 |

Isolated tip geometry suggested a two-flank support reduction of √2(1−cos16°) = 0.05478, versus a nominal normal demand of 0.04965. That calculation omits the backing contacts. The opposite tradeoff is that a tip's horizontal and vertical spans increase from 1 to cos16°+sin16° ≈1.237. The full layouts could not retain the roll: **0 of 88 tips** sustained ≥10° in their requested direction after final release.

The gate required ≤0.003 peak violation and at least half the tips on each treatment flank retaining ≥10°, or a direct legal improvement. A low no-roll residual cannot trigger a finish. In particular 0.002087 is *not* an improved side or certificate of near-feasibility. The best no-roll peak still had 1,417 pair penetrations above 10⁻⁸, and 76 wall components outside. All four treatments and four controls finished; 32 hinge LPs, 9,120 SAT calls, no final LP or angle polish. CPU used ~1.22 s for inventory and 18.29 s for the comparison excluding compiler subprocess. This does not exclude other n738 packings.

## Recheck without a new fit

```sh
sha256sum -c checksums.txt
./run.sh ../../s13.csv out audit
```

The audit checks both source-group hashes, all six legal CSV receipts using all three parser routes, and all 271,953 unordered pairs in each of the eight frozen screens using a second support expression. The `screen*.npz` files are **invalid soft states**, not candidate CSVs. The [comparison](out/result.json) records every stage. For reproducing the original run in a separate directory, the script's original modes were `inventory`, then `roll`, with the same argument order. Optional fourth argument: g9 import root. Dependencies: NumPy, SciPy, pandas, mpmath; only the original roll requires a compiler.
