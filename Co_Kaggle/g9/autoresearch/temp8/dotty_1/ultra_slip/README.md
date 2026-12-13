# n355: independently deformable crossed-slip islands

**No score offer.** Predeclared gate: 355 actual unit squares in side 18.985. A hypothetical verified seed at that side would save 0.03866753 across 61 frame-derived sizes (projected local 22.03846455, not an actual improvement). Best constructive count was 292 (after sub-micro-unit padding just over the target side); the strongest robust all-axis cap was at most 342. No archive coordinates, no global nonlinear refit, no Kaggle submission.

## Exact mobility construction

For each island, generate cells (i,j) from a local unit lattice. Its independently movable local centers are (i+u_j,j+v_i), where row slips u are nondecreasing and column slips v are nonincreasing. For a pair with positive index difference in i: if j does not decrease then horizontal separation is at least the i difference; if j decreases then vertical separation is at least the absolute j difference. A pair with the same i already separates along j. Therefore all tiles in an island are nonoverlapping for any displacement in this opposite-monotone cone, with **both** row and column slips free. This is not approximated by a soft penalty.

Three or four nonperiodic oblique power cells, surrounded by an axis boundary reserve, provide separated interior domains with markedly different bearings. The LP maximizes wall slack for each island subject to orientation-specific square support inequalities, and tries new boundary lattice sites in the exact cone. Unlike fixed rigid modules, the corners and all internal row/column center offsets can move coherently. The matched rigid arm receives the same cells, bearings, candidate-generation phases and full-island translation, but no crossed slip.

Refill outside the actual occupied tile polygons, not outside the original separating cells. At any proposed axis row height remove the tilted obstacles' exact 1-D Minkowski-center intervals, fill continuous free intervals by earliest feasible unit-separated centers, then choose mutually spaced row heights by a finite dynamic program. Matched variants use horizontal/vertical rows and independently phased side reserves separated by a one-unit center gap. The latter beats the whole-width policy in 13 of the 24 layouts. This row-family construction does not assert global maximum axis count.

Analytic controls:
- Recover a nine-square tilted double-slip fixture inside a deliberately tight convex envelope, at width 3.4728531512530805. LP actually uses both slip ranges **0.25 and 0.22**. All three pinned v20 routes pass.
- Recover four axis fillers around the central 45° unit tile at side 2.70710878118, all three routes.
- Regression for a clipped refill interval whose right wall lies *inside* the blocker: no artificial endpoint is allowed. The final acceptance code asserts that uniform sub-micro-unit safety padding has not moved the result outside the intended box. Earlier `probe/` artifacts were invalid at the target due to this endpoint bug and are not evidence.

## Actual counts

All 24 final layouts are exact whole-unit geometries, accepted with coordinate text preserved, after Python float serialization, and after default pandas parsing and resaving. The best:
- Crossed slip: **291**, verified side 18.97922803197052, median count 285.5. SHA256 `fd1c3df056a2fcc8116c76ac180653c1e1495104f1e2dfe89697d2c09e28eea2`.
- Matched rigid: **292**, verified side 18.985000359700045 (numeric clearance), median count 286.5. SHA256 `834b8de544664dbfb99530f2082d4bce06dbb3cc1cebabb1d3860f80e897fcea`.

Slip admits 5–14 more tilted tiles in every matched pair, median +10.5, but after real axis refill it wins 5/12, loses 5/12 and ties 2/12. Both results are worse than S13 for their actual counts (n291 17.53553, n292 17.59002).

## Stronger exclusion around every tested core

For each of the 24 actual tilted cores, use a generic unit-spaced global marker lattice with exactly floor(L) markers on each side. Each axis-aligned unit square must own a distinct marker, so its center lies in that marker's clipped unit cell. For each cell check whether any center avoids every tilted square's Minkowski obstacle via the complete arrangement of polygon-edge intersections and cell corners. Cells with no allowable center are excluded even if axis rows are staggered, disappear, or do not exist. Axis-axis collisions are not counted, which leaves this as a conservative upper. A generic infinitesimal phase can avoid edge incidences; closed marker-cell tests retain the continuity limit of any valid assignment.

The exclusion can be made robust over independently movable tilted poses. Erode every nominal configuration obstacle by Euclidean distance δ. If a tile translates by vector d and changes angle by Δθ, its convex collision obstacle moves in Hausdorff distance by at most ||d||₂+|Δθ|/√2. Support-function inclusion then ensures the eroded nominal polygon is contained in the actual obstacle for every pose satisfying that bound. The eroded cell model remains optimistic, including any independently allowed changes even if the core itself would collide after them.

| Allowed displacement δ of each retained obstacle | Highest total cap across all 24 cores |
| ---: | ---: |
| 0 | 310 |
| 0.06 | 321 |
| 0.12 | 330 |
| 0.19 | **342** |

The δ=0.19 case includes, for instance, **simultaneous independent 0.10-unit center moves and 7° bearing changes** for every core square. Even with arbitrary continuous placement of all axis tiles, none of those 24 neighborhoods supports n355. These are guarded floating-point geometric tests, not interval arithmetic. The cap keeps the same tilted count and does not exclude other island layouts, new tilted tiles in the refill, different orientations, or unrestricted n355 layouts. The all-axis cap control independently replays the five-tile case and an intentionally blocked center cell under erosion.

## Replay

From `Co_Kaggle/g9`:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m autoresearch.temp8.dotty_1.ultra_slip.islands --out crossed_slip_run/final --trials 12
python -m autoresearch.temp8.dotty_1.ultra_slip.upper --out crossed_slip_run/exact_upper --constructive-receipt crossed_slip_run/final/receipt.json
```

The stored compact construction receipt retains trial counts and verification. The full construction receipt is generated on replay. The recorded cap receipt and best layouts accompany it. No CSV is a competition submission.

