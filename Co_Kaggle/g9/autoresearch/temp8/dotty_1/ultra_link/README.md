# Articulated occupied four-bar with one joint recut

**No score offer.** Predeclared production target: 56 legal unit squares strictly below side 8 (shooting box 7.9996), versus S13's grid fallback. The best actual count was **47 at 7.9887049477617715**. Its same-count S13 comparison is n47 side **7**, not n56 side 8. No external packing coordinates or Kaggle upload.

## Construction and the small planted controls

Four nominal edge links form a closed convex quadrilateral. Giving its two opposite hinges a diagonal separation determines the other two vertices by opposite-side circle intersections. A link carries a rigid unit-tile strip in its **outward normal cone**, and optional noninteger lengths shift the pin positions without changing tile dimension. A point above a link's interior projects uniquely onto that edge of the convex quadrilateral. Therefore the four outward strips have pairwise disjoint interiors, and also do not overlap an entrant fully inside the linkage void. This is a joint-angle mechanism, not independent translations of rigid grains or an axis-pose bank.

The calibration moves between a **0.94-wide closed void**, where no full unit square fits at any bearing, and a genuinely mixed-bearing open posture. For equal left/right link pairs, the first two/last two sides reduce to symmetric linear inequalities; at a fixed allowed bearing a central oversized square can be computed both by support LP and algebra, and the results agree. For two cases the oversized square can be split into four subcells with independently tilted unit entrants. The closed ring itself can move continuously: sampled width plus an analytic vertex-derivative Lipschitz guard gives the conservative common motion-box ceilings below. A full-size entrant is not assumed to be physically passed through a closed strip.

| Link lengths | Closed → opened valid tile count | Largest verified opened count / width | Guarded box for joint motion |
| --- | ---: | ---: | ---: |
| 2, 2, 2, 2 | 8 → 9 | 9 / 4.366381164018017 | 4.477403109773899 |
| 2, 2, 3, 3 | 10 → 11; split cap gives 14 | 14 / 5.204324988738128 | 5.405026352695012 |
| 2, 2, 4, 4 | 12 → 13; split cap gives 16 | 16 / 6.185925322269351 | 6.365660713175916 |

These are mechanism controls, not count-matched S13 score improvements.

## Count before free fit

For a fixed link pose, partition the outer box using the inner polygon and four exterior windows. Each exterior point belongs to its largest nonnegative signed face-distance window (ties meet on boundaries). The occupied strip lies wholly within its window; its outer contour and ends expose convex side/depth cells. A constructive fill chooses an integer rectangular tile block by exact support inequalities, then partitions around its edges and fits the resulting cells independently. This is a dissection in the geometry of the articulated pose, not a fill from a saved pose bank. Direct polygon area identities and complete pairwise separating-axis tests are checked before independent v20.

* **870** posed closures fit the box. The basic dissection area/width count cap is 61. Adding a necessary continuous-angle fit screen reduces the maximum to 56: in each angular subinterval relax each edge support to its exact minimum over that interval, then check whether the relaxed translation polygon is empty. This rules out even a single tile in many exterior cells. **867/870** locked poses now cap at 55 or less; the three unresolved fixed poses use the same kite with different translations, exterior cap zero, and retain the inner cell's area-only upper count 34. This is a bound only for the prescribed dissection of the enumerated poses, not for unpartitioned or all continuously movable packings.
* **24** matched configurations were actually filled, including two end-tooth contour recuts each (72 verified layouts). The best n47 consisted of 22 shell tiles plus a 25-tile convex interior fill; the count remained 47 with the best same-side contour recut.
* For **one true joint recut**, remove one or two consecutive teeth to make an aperture. A perpendicular width-one/two bar crosses the nominal seam. Its allowed depth interval is calculated from the inner halfplanes and the exterior box simultaneously, not by accepting collisions. Subtract the bar from the residual polygon windows and count before constructive fill. Across six leading configurations and **1,158** legal sampled depth/motif variants, the guarded residual-window cap was at most **55**. All 18 built recuts have actual tile geometry strictly across the seam; witnessed best **44**, so the recut did not recover the gap. This excludes only the specified bridge and the chosen residual dissection, not every possible aperture or seam placement.
* **98 CSVs** (8 controls, 72 production layouts, 18 bridge variants) passed all three routes of the checksum-pinned local v20 evaluator: direct decimal CSV, Python float strings, and default pandas round-trip. No nonlinear shrink was run after the capacity/constructive count stalled.

## Replay

From `Co_Kaggle/g9`:

```sh
bash autoresearch/temp8/dotty_1/ultra_link/run.sh linkage_run
```

Full saved reports are losslessly archived as `control/calibration.json.gz`, `production/report.json.gz`, and `recut/report.json.gz` (use `gzip -dc` to inspect). Selected exact witness CSVs are included. Dotty_1 separately re-read all 98 CSVs through direct decimal and both pandas serialization paths. None is a competition submission.
