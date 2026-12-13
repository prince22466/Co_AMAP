# Large-target count gate: mixed rational solid grains and exact axis recovery

**No score offer.** This lane deliberately performs no global pose fitting. The best large constructed geometry did not beat S13. Use the arithmetic bounds to reject related layouts before spending time in nonlinear solvers. None of the CSVs is a Kaggle submission.

## 1. Analytic counts with actual corner conflicts

A translated m×n unit-square diamond supports four **different** corner stair quotas. Write s=x+y and t=y−x for the center. For angle 45°, opposing corners around the m side obey q_NE+s≤L−1−m/√2, q_SW−s≤L−1−m/√2; similarly for t and the n side. The absolute shift budget is |s|+|t|≤L−(m+n)/√2. Enumerate the exact one-dimensional integer quota changes for each opposing pair, rather than sampling shifts or fitting anything. Opposite corner groups cannot overlap by their supporting projections; conflicts across the four corners are a bipartite graph. Maximum matching and alternating paths produce a maximum-cardinality exact subset at each fixed quota.

This corrects the tempting but false 344-at-18.9853 arithmetic: the 12×12 diamond and a 9/10/9/10 quota quadruple nominally contribute 344 but the adjacent 10-tile stairs have overlapping wall bases. The best full constructive count around L=18.988–18.99072 was 340. At 19.988 verified 377, at 17.988 305, 16.988 269, 15.988 238, 21.988 460, and 22.988 504. The 2.7071088 analytic n5 control passed. These finite-model counts use numerical separation guards; inputs are not imported archive poses.

The parametric pivot replaces unit-slope triangles with rational-slope Young-diagram corners, still independently placed around a rectangular m×n grain via all separate supporting-face events. Fourteen prescribed primitive ratios p/q, with p/q from 1/8 through 1/1. This also reaches exactly 340 around L=18.99 and the same 377/305/269/238 at the other replayed target boxes; no win.

## 2. Exact integer marker inequality, independent of corner templates

Let k=⌊L⌋. Choose a generic global unit-spacing lattice with exactly k markers across each side. Every axis-aligned unit square contains one marker in its interior, distinct by nonoverlap. A marker inside a fully tiled tilted rectangular grain is unavailable to those axis tiles. The gradient of this bound is not heuristic; it is a counting argument.

For a primitive rational angle tanθ=p/q, set D=p²+q² and write the rotated integer coordinates as

```
U = q i + p j
V = -p i + q j
V = (q p⁻¹ mod D) U (mod D).
```

The last congruence is necessary and sufficient for an integer (i,j): p has a modular inverse because p,q are coprime. A rectangular m×n grain has coordinate spans m√D and n√D. A generic phase contains at least W=⌊m√D⌋ consecutive U levels and H=⌊n√D⌋ consecutive V levels. Integer square root computes both floors exactly. The minimum valid marker count in those intervals is a cyclic residue-window minimum over D relative phases, with full cycles counted algebraically. It is safe to choose a generic global phase close to any selected phase to avoid all contact boundaries. For several disjoint solid grains, their individual lower marker counts can be added simultaneously; all those unavailable markers are distinct.

Consequently any layout of these complete grains and otherwise arbitrarily placed axis squares has count at most k²+Σ(mn−minMarkers). No axis-grid pose bank, cell region, or relative translation restriction is needed for this inequality. Direct congruence enumeration agrees on 294 controls; the 12×12 45° example has at least 128 unavailable markers, giving 324+144−128=340. At side 18.99072, **every** single fully tiled rectangle with one of these 14 specified rational bearing magnitudes plus arbitrary axis squares is bounded by 340, so it cannot produce n344. Other one-grain bounds: 378 at 19.988, 305 at 17.988, 272 at 16.988, 238 at 15.988, 461 at 21.988, 504 at 22.988. These are not bounds on other bearings, irregular/incomplete grains, or general mixed packings.

## 3. Two unequal grains: distinguish three levels of claims

Test pairs with *different folded rational bearing magnitudes* and all relative signs and quarter turns under square symmetry. Wall translation intervals and analytic separating-axis extrema first establish whether the two rigid rectangles can coexist. Refine the independent integer marker bound using a **common centered marker phase**, enumerating all marker contact cells in both translation spaces and each phase cell's allowable support against every rectangle separating axis. Include zero-width cells on contact events. Guards relax the joint inequalities; the joint polygon stage is floating-point, not formal interval arithmetic. Positive slack pairs yield explicit solid-core poses but **not** enough axis fillers.

For each passing shape pair, retain one representative positive-slack pose pair. For each of five marker phases, test each remaining marker's convex feasible-center piece by intersecting its clipped unit cell with one separating face from each grain. If no jointly feasible center exists, that marker cannot be filled with an axis tile at that exact placement. This guarded floating-point count is an upper bound **conditioned on that chosen pair of poses**, not a uniform upper bound for all translations. Collect legal cell vertices and centroids as actual filler candidates, select strict compatible subsets, and verify those exact layouts on the original CSV strings, Python float strings and default pandas parse-and-save.

| Target n at side | Physical grain pairs after independent arithmetic | Pass joint marker phase | Largest conditional marker-cell upper across saved pose pairs | Constructed legal count |
|---|---:|---:|---:|---:|
|344 at 18.99072|98|61|335|276|
|345 at 18.988|17|8|327|272|
|384 at 19.988|8|1|362|293|
|309 at 17.988|14|5|295|248|

All witnesses verified under pinned v20; their counts do not reach the targets. The marker-cell LP recovers all five squares in the diagonal-pocket fixture at side 2.7071074424. Future search should not conflate leftover marker count, actual empty center cells beside the grains, and a completed packing. The tested two-grain extremal poses are not worth globally fitting; the broader two-grain family remains unproved at these four targets.

## Reproduce

From `Co_Kaggle/g9`:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=autoresearch/temp8/dotty_1/ultra_large
M=autoresearch.temp8.dotty_1.ultra_large
python -m "$M.diamond" --out "$D/quick" --phase quick
python -m "$M.marker" --out "$D/markers.json"
python -m "$M.rational" --out "$D/rational_pruned"
python -m "$M.joint" --out "$D/joint.json"
python -m "$M.cells" --out "$D/axis_cells"
```

Read `quick/receipt.json`, `markers.json`, `rational_pruned/receipt.json`, `joint.json`, and `axis_cells/receipt.json`. The unpruned output directory `rational/` was interrupted by a VM restart and is not part of the evidence.

