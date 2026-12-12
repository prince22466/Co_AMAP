# n56: clearing a transverse chord is not the same as clearing a physical slot

**Result: no restored n56 under 8, no n58 fit, no change to any submission.** Eight matched deterministic endpoint choices, not a random restart bank. Both arms' best exact width is 8.000000210000001 after a common hard polish. All 32 restored/polished n56 layouts pass the four saved-byte v20 routes. The useful new constraint is an orientation-independent **1.14 wall barrier**, derived after the runs; it does not prove that n56 is impossible.

## What was selected and changed

For folded tilt t in [0,pi/4], put c=cos(t), s=sin(t), h=(c+s)/2 and k=(c-s)/2. At transverse distance d from a center the true square chord length is 1/c for d<=k and (h-d)/(cs) in a nonempty corner (the upright limit is literal). Its interval of length >=1 has radius **r=h-cs**, not just the flat plateau's k. Thus for each x or y projection the sorted lower and upper endpoints l and u must satisfy l[i+7]>=u[i] for every i to avoid a positive-width eight-unit obstruction. This is equivalent to coverage depth at most seven away from isolated ties. We compute both the depth slabs and the separately sorted endpoint deficits; the integral of max(0,depth-7) agrees to 1e-9. Slabs below 1e-11 are not counted as blockers. Polygon edge intersections near vertex breakpoints separately check true aggregate lengths including fractional chords. The solver objective uses sorted deficits, not only the five known sets.

The initial ranking used r>=sqrt(1/2)-1/2 and the far endpoint reaching h+r>=sqrt(2)-1/2 inward from a wall. Hence eight centers on one side must reach at least 3/sqrt(2)-1 = 1.12132... from the wall. The code also tests the corresponding multi-group interior span conditions. All shifts are per-center L-infinity necessary motions with box midpoints aligned, not travel costs or sufficient conditions. Of the nine legal tight leaders, rounded #02 needed the least guaranteed motion, 0.244098. It had five x-slab obstructions and no y ones. Rounded #15, despite having more large tilts, required at least 0.611909. The sharper post-test proof below raises these two floors to **0.262778** and **0.630589** and preserves the ranking. The alternative angle-cap field in rank.json describes a hypothetical final global cap, not a bound on change from initial angles.

The exposed ordered (latest lower, earliest upper) pairs of the five #02 slabs were (40,31), (52,48), (7,49), (53,27), (29,53). Covering the exposed endpoints takes at least four distinct labels and there are eight minimum assignments. Each uses 53 twice, opposite faces on the two slabs where rotation can help. For each assignment shrink the selected faces and those of their immediate receiving neighbors (7–9 total tiles) to local rectangles. Transverse = reduce local x width; parallel control = reduce local y height by the same factor on the same labels. All 56 centers and angles remain free. The local rectangular SAT includes independent support extents, signed angle derivatives and full wall penalties. Eighty numerical directional checks of the objective produced max error 1.44e-8. Both arms use the same deterministic angular nudge, conventional seed-endpoint and sorted virtual-chord penalties, then drop the guidance at every width step. There is no global shape scaling, pinning of rails, or use of external poses.

| local width factor | .35 | .50 | .65 | .78 | .88 | .94 | .98 | 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| transverse: rectangle SAT+walls and no virtual unit blocker | 6 | 5 | 5 | 0 | 0 | 0 | 0 | 0 |
| parallel: same test | 8 | 5 | 5 | 5 | 1 | 0 | 0 | 0 |

Counts use the unexpanded poses and box 7.99995. The virtual test looks at **unit** square chords at these centers and angles; no virtual blockers does *not* imply unit squares fit. This is a staged optimization, not a continuous legal motion claim. The first thinned poses were stored and verified by independent vertex projections. Only hard unit outputs were evaluated for a potential score. Their center expansion for hard feasibility is disclosed, never billed as improvement. Both stages of each result have all 1,540 pair SAT gaps checked by projecting vertices, plus extent, chord, and parser checks. Smallest hard separation ~2e-8; wall roundoff <3e-15. All eight transverse hard-polished cases clear the original 1.14 wall-count test, yet all eight have new or surviving interior x-chord obstructions. All eight parallel controls also have an x or y obstruction. Raw bests 8.000414522767079 (transverse) vs 8.000318884611916 (parallel), polished 8.000000210000001 each. Do not scale this face-cut schedule. A future use of the bound is to reject wall-heavy seeds *before* local search at insufficient center radius.

## Independent finite proof: a wall strip cannot contain eight centers

Claim: if eight nonoverlapping unit squares lie in a containing square of side strictly less than 8, at most seven of their centers can be within **D=1.14** of one specified wall, regardless of tilt. Equivalently a feasible sub-8 packing can have at most seven such centers per wall. The proof does not assume the experimentally selected contact graph. It works for a subset of any larger packing. The certificate is rational and applies to an entire range of placements, not to sampled poses.

Place the wall at x=0 and slice at q=0.92355. A relevant center has x in [h,D]. Put w=c+s. The chord length f on this slice satisfies

    f >= min(1/c, (w-q)/(cs), (w/2+q-D)/(cs)).

This follows by substituting the two most distant allowable center locations into the corner formula. All chords are positive by the bounds below. Their y-order on the probe is strict in interiors; touching is allowed. The sum of their lengths, adjacent gaps and terminal gaps equals the containing side.

Split by u=tan(t/2) at 0.176 (about 19.96 degrees). Low tiles have plateau on [q-H,q+H], with H=min(c-q, q-D+k)>0, and f=1/c>=1. For high tiles the lower bound above gives **f>=0.981**. We recover the shortfall by charging at the two ends of the high subsequence. Two local inequalities suffice:

1. **High next to an end wall along the probe**: f plus the terminal gap is >=**1.064**. If d=|x-q|, then the gap and the chord together reach at least h+min((1/2-s d)/c,(1/2-c d)/s) from the wall, by intersecting the two upper or lower square half-planes and using the tile's full height to that wall. Use d<=max(q-h,D-q).
2. **High next to low**: their two lengths plus the intervening gap are >=**2.039**. Denote the high and low angles by t and v respectively. The high corner occupies horizontal distance a=max(0,d-k)=s-f c s to its plateau, where a=0 on the plateau. Moving the probe toward that tile's center by min(a,H_low) makes both its boundaries extend outward at slope magnitude at least tan(t); the neighboring low tile's corresponding face moves by at most tan(v) per unit. Since the two intervals stay nonempty and cannot cross, their original gap is at least (tan(t)-tan(v))*min(a,H_low). Add f+sec(v). Replacing f in this expression by a valid lower bound is safe: the derivative with respect to f is at least 1-(tan(t)-tan(v))cs >= 1-s² >0 wherever differentiable.

In wall_barrier.py, c=(1-u²)/(1+u²), s=2u/(1+u²) use only rational arithmetic. Split the low and high ranges into 160 bins each. For every high bin use its left endpoint for a lower bound on 1/c, and its right endpoint for the corner expressions: both corner fractions decrease in w on [1,sqrt(2)] since q<1 and 2(D-q)<1. In the final bin bound w by 1.414214, with explicit squared comparison. For a low bin the plateau clearance uses the larger angle, and sec(v) the smaller. In each pair of bins use the small-angle sin(t) and an upper bound on cs to bound a after the monotone replacement. The 25,600 interval comparisons check **all** parameter combinations. For the last high bin the half-angle upper endpoint is rounded outwards; actual t never exceeds pi/4.

Among the eight ordered squares, if none is high then the total already reaches 8. Otherwise charge the first high and its predecessor (or the wall), and the last high and its successor (or the wall). For a single high charge only its first end. No tile is charged twice, including when further highs occur in between. Each uncharged high costs at worst 0.019 below 1, and other gaps are nonnegative. For example six highs with low ends give at least 2*2.039+4*0.981=8.002. All 255 nonempty high/low orders give >=8.002 by exhaustive integer enumeration; the all-low case gives 8. This proves the claimed obstruction. The constants are conservative; no sharpness or literature priority is claimed.

## Reproduction

From the G9 project root, choose a fresh output directory:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
M=autoresearch.temp8.dotty_1.astra63_chord
D=autoresearch/temp8/dotty_1/astra63_chord/replay
python -m "$M.dislocate" "$D"
python -m autoresearch.temp8.dotty_1.target318.witness_audit "$D"
python -m "$M.wall_barrier"
python -m "$M.summarize" "$D"
```

Files: prereg.json records the branch choice before optimization. trial/rank.json contains all leaders and the endpoint hit sets; trial/receipt.json the trajectories and pose-level hard diagnostics; trial/four_route_audit.json verifies saved bytes; trial/summary.json independently checks SAT/walls; wall_certificate.json contains the exact-rational inequalities. One CPU thread, about 22.3 CPU seconds for the original optimization and score loop. No repository or competition action.


## Archived evidence

From `Co_Kaggle/g9`, extract `tar -xJf autoresearch/temp8/dotty_1/check_1013/n56-astra63-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `f9ea2805f68add9e2b0f2b5aa574c71d8edee7f2ec111fb3d693fb55800a3dfc`. For the chord test's input witnesses also extract `check_0943/n56-phasehub-evidence.tar.xz` into the same Temp 8 directory.
