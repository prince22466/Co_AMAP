# Rational contact-word staircase strips with exact interval antichains

**No score offer.** Predeclared open target n111 at side 10.9996 and a smaller n108 incumbent check at 10.9047. No nonlinear work, imported candidate poses, or Kaggle upload. S13 n107/n178 inspired the motif signature (staggered diagonals with a repeated transverse step), not the coordinate construction.

## Rational substitution

Generate the rotation exactly as the rational Pythagorean pair c=(q²−p²)/(q²+p²), s=2pq/(q²+p²), using half-angle p/q. In tilted-local coordinates each rung advances one unit longitudinally and either 0 or d=c−s transversely. A mechanical word with slope derived from d and (c−s)/(c+s) tracks the world diagonal; integer-word variants and a short expansion joint are available. Each rung can keep a variable count of unit tiles along its transverse axis. No rotations or centers are fitted. Two facing strips meet between analytic opposing axis staircases. Fixed-axis support conditions reduce contact appearances to intervals of one common diagonal displacement, whose endpoint events and interval interiors are enumerated. Once each side is independently exact, maximum bipartite matching removes the least number of overlapping cross-strand tiles in each retained pair.

The braided extension longitudinally shifts the tiles within each rung by a sequence nonincreasing in transverse index. If a pair in different rungs loses its transverse separation, the later rung must be in an equal or earlier transverse lane, whose longitudinal shift cannot be smaller. The longitudinal separation therefore remains ≥1. This yields a second exact construction without global fitting.

Construction screen:
- Plain word: 12,957,230 individual displacement-event evaluations and 260,262 selected strip pairs. Best 105 at the 107 benchmark; best 107 at the n111 gate.
- Braided word: 6,642,568 displacement-event evaluations and 111,941 selected pairs. Best 106 at n108 gate and 107 at n111 gate.
- The n107 benchmark is not recovered (small fixture and method are validated, not claimed equivalent to the S13 template).

Best exact paired witness at the n111 width is **107 squares at 10.99960019999203**; at the n108 width **106 squares at 10.904700198094012**. These do not reach the requested counts or improve S13 at their own counts (n107 side 10.84666719, n106 side 10.82290804). All actual listed releases pass pinned v20 via text-preserved coordinates, Python float strings and default pandas round-trip.

## Variable longitudinal intervals: exact single-strand antichain

Replace a shared braid phase by independent longitudinal shifts assigned to a monotone field on the rungs. Each location's wall and corner-stair constraints gives a union of allowable closed longitudinal intervals by subtracting fixed Minkowski obstacles. Let i≼j when j is no earlier along the rung sequence and no later in transverse index. The permitted shift for j may not be smaller than that for i. For a selected tile interval l_i≤s_i≤u_i, a feasible assignment exists exactly when every comparable selected pair obeys l_i≤u_j: choose s_j as the maximum lower endpoint among all selected predecessors. Thus incompatibility i≺j iff i≼j and l_i>u_j defines a transitive strict poset. A maximum antichain (Dilworth/matching) yields the correct count for the sampled strand geometry, including mutually exclusive interval alternatives for the same tile. Ninety small cases agree with direct brute-force cardinality.

3,600 exact individual antichains were evaluated. Ignoring where the two strands physically meet can now give optimistic totals **111** at the n108 gate and up to **115** at the n111 gate. Their realized endpoint/midpoint pairs still top out at 105 and 107.

## Joint interval rejection without free fit

For credible pairs of selected individual antichains, keep each tile's entire variable longitudinal interval. On any separating axis the largest possible projection is attained at one of the interval endpoints, so a cross-pair with no possible separating axis is a **mandatory conflict for every continuous longitudinal adjustment** in those ranges. The maximum independent set of this forced-conflict graph upper-bounds possible count before checking subtler constraints or running nonlinear optimization.

| Gate | Strong pairs with favorable individual counts | Excluded by forced cross-strand conflicts | Best conditioned total cap |
|---|---:|---:|---:|
|n108 at 10.9047, axis banks 8/9|341|341|105 = 83 axis + 22 tilted|
|n111 at 10.9996, axis banks 9/8|2,392|2,392|108 = 83 axis + 25 tilted|
|n111 at 10.9996, axis banks 8/9|1,071|1,071|106 = 83 axis + 23 tilted|

All 3,804 selected promising pairs fail before the optional joint disjunctive LP/MILP. These are guarded numerical bounds on the retained candidate antichain pairs and their longitudinal intervals, **not** a proof for other antichains from the same raw branches, different horizontal displacements, other axis-stair profiles or unrestricted n111.

## Positive controls and replay

Exact rational plain and braided nine-tile strips each pass all three routes; the braid reduces the fixture's enclosing side from 4.3820874194 to 4.3100105699 while keeping every tile. This is a geometry/reconstruction control (ordinary n9 allows side 3), not an S13 gain. The familiar axis-plus-one-diagonal analytic control independently certifies five at side 2.70710878118.

From `Co_Kaggle/g9`:

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m autoresearch.temp8.dotty_1.ultra_word.word --out words_run/final --mode word --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_word.word --out words_run/braid --mode braid --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_word.interval_word --out words_run/interval --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_word.joint_word --out words_run/joint --baseline submissions/submission_13.csv
```

The joint receipt reproduced byte-for-byte; the stored exact diagnostics were also reread under the pinned metric. No CSV is a competition submission.
