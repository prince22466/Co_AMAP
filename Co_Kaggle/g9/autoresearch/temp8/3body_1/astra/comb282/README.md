# Interleaving chiral combs, n282: negative preflight

S13 already fits **273** in **16.97811936**, and n274–282 default to 17. Size 282 at side 16.990 would project a cumulative 0.018386313 over 37 counts via frame lifts; at 16.980 the conditional projection is 0.039305583 over 41 counts. These are hypotheticals, not score changes. No external layouts, optimizer fits, or submissions.

Each open comb owns four disconnected rigid tiles with relative centers `g*(j−1.5, hand*(j%2−0.5))` for j=0,1,2,3. Opposite hands can overlap bounding boxes and convex hulls while their **occupied polygons** are disjoint. At each coarse marker, left and right hands choose 25 independently translated/rotated states. The nominal coarse grid is *not* a forced lattice of tile centers. Boundary teeth outside the box are stripped; our upper bound also allows *arbitrary* interior tiles to drop out. Four prespecified profiles vary macro pitch, base bearing, and tooth spacing, including a wider-throat interlock. One unit-square polygon SAT test handles collisions everywhere, not rectangle occupancy. The widened-profile two-comb control (same geometry and bearings as real profile 3) fits eight; each convex hull contains at least one center of the opposite comb to depth 0.5164, so a convex-envelope solver could use only four. Minimum cross-comb separating-axis slack 0.04879; clearance within each comb is also positive. The control is not a packing record.

| Fixed marker profile | Outer candidate teeth U | Unchipped upper V | Arbitrarily chipped upper | Numerical legal count found | Chipped upper even with independent tooth motion* |
|---|---:|---:|---:|---:|---:|
| Mild macro spacing, 1.003 |262|255|260|253|266|
| Compressed, 0.986 |272|208|256|168|264|
| Tightly compressed, 0.965 |283|210|264|153|271|
| Widened throat at 0.972 |276|146|243|113|247|

*Each selected *individual square polygon* can move by Hausdorff distance ≤0.025 from its selected pose in a common fixed frame. Permits independent translations and/or rotations; not unrestricted macro registrations. Bounds are finite/combinatorial, computed on conservative floating polygon geometry, not formal interval trigonometry, nor a general packing theorem.

**Upper.** Consider each slot's best possible number of eligible labeled teeth disregarding every conflict; their sum U is an overcount. Within each coarse block form every compatible pair of opposite-handed states including empty. Along each horizontal stripe run a maximum-weight transfer over these compound states, enforcing all cross-edges between successive blocks, and ignoring all other stripes. Do the transpose as well; V is the smaller sum of independent stripe maxima. Nonadjacent same-stripe pairs are too far apart in the local reference axes (macro separation ≥7.72 longitudinal or ≥3.86 across rows; loose tooth supports to the macro marker, incl registration offset, <2.55 and <1.65 respectively). Omitting any edge is a relaxation, not an obstruction. The primal accepted layouts separately test *all* pairs without neighbor screening; each saved CSV is replayed as its original decimal fields, pandas round-trip, and pandas default. All are worse than same-count S13.

For an arbitrarily chipped witness counted as W distinct actual tiles, assign each tile to exactly one nominal tooth, breaking ties for shared/coincident tiles (never crediting a tile twice). If b placed motifs omit one or more eligible labeled teeth each, then W+b ≤ U. Erasing those b chippers loses at most 3 surviving teeth apiece because every motif starts with at most 4. Every remaining occupied motif is unchipped and is simultaneously feasible in the guard-relaxed intact graph, so W−3b ≤ V. Hence **W ≤ floor((V+3U)/4)**. Empty slots cannot invalidate the inequality. A chipped boundary tooth present only in the optimistic enlarged clipping box is eligible and counts as missing if absent.

**Guards.** With `p` we require separation >SAT required+2e−8 and frame interior by 2e−8 to produce actual candidates. With `u` count near-wall teeth optimistically and omit pair conflicts unless *every* SAT projection strictly overlaps by about 2e−6. With `v`, use 0.050002 instead. Indeed the four signed facet directions and their opposites of the square Minkowski difference all contain the radius-0.050002 origin-centered ball if their minimal penetration exceeds that margin. Under two independent 0.025 Hausdorff perturbations the support functions change by at most 0.05 in every direction; the difference must still contain the origin strictly. The relaxed wall allowance of 0.050002 is more generous than the required 0.025. Real starts use a contiguous footprint array; tile omission proves the bound for all subsets, not only contiguous fragments. Comparison checks over 4,096 labeled six-slot combinations per profile/guard brute-force every constraint and reproduce the dynamic stripe count. Relaxed-state primal solutions themselves need not be physically legal; only `strict*.csv` and `toy.csv` are validated layouts.

Reproduce from here (pinned helper paths may be adjusted for installation):

```sh
export PYTHONPATH=../../../local_replay:../../../seam:../../../analytic:../../../interlace:../../../lattice:../../../growth
./replay.sh ../../../s13.csv > /tmp/comb282.json
cmp /tmp/comb282.json receipt.json
```

This test retires these pose neighborhoods, including small independent deformations and chipping. It does not exclude other motifs, coarser phase shifts, or a wholly different packing of 282 squares.
