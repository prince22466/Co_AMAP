# n52 → n53: two real entrants cannot replace any one of the nine designated tiles at 7.780

**No score offer.** The centered, unchanged S13 layout contains 52 true squares in side **7.7071067811865532**. In the target box of side 7.780 we tested removing one of nine designated tiles and preserving all other 51 exactly. For each deletion, *anywhere in the box and at any bearing*, all possible additional unit-square centers lie in a region of diameter **at most 0.348030**, conservatively. Two disjoint unit squares need center distance **at least 1**, because each contains a centered disk of radius ½. Thus none of these nine single-tile replacements can produce 53. One entrant is always possible by restoring the deleted pose; the independent audit retains that positive control for every deletion.

This conclusion applies to precisely this mounted donor, these nine deletions, and side 7.780. It does **not** preclude a different release, a different mount, two or more moving donor tiles, or an unrestricted n53 layout. The proposed continuous two-support production solver was **not run**, because the preflight excluded more than that family. No target poses or Kaggle action.

## Motivation and miniature positive control

Two unaltered support edges can determine a new tile's center continuously as its bearing changes. For signed host normals n₁,n₂, the contact equations nₖ·p=bₖ+hₖ(θ) determine two coordinates simultaneously; the supporting corner must also lie on the finite edge, not its infinite extension. These are physical contacting features, not a sampled pose graph or mere nonoverlap inequalities.

We tested this mechanism in an independent **six-square fixture**, not in the real target. Four literal upright guards bound two keys from bottom/left and bottom/right. Their horizontal support separation is 2.7. For every tan(θ/2) in [.32,.34], both keys contact their two finite segments and remain mutually separated: their explicit conservatively bounded SAT margin is at least 629608957/53594009690 > .0117 before tiny serialization guards. At tan(θ/2)=1/3 (cos,sin = 4/5,3/5), the guarded six-square CSV passes raw, pandas round-trip, and pandas default v20 (side 4.7). The fixed **45°** control misses the tip of a required finite support even though its infinite line exists. Narrowing the prescribed separation from 2.7 to 2.6 makes the same individually supported 3–4–5 keys collide. These match two separate failure modes: feature incidence versus mutual nonoverlap.

The previous guided region in `research_astra_solver/joint53/selection.json` supplied only the nine *original n52* indices 4,5,10,21,41,42,44,45,46. Its registered search width was 7.822675, not our 7.780. Its winning changed rows, soft states, pool and repair files were never loaded. Only S13 n52 is parsed, stopping immediately after its last row; its SHA confirms provenance. All three transports of the literal n52 have minimum independently enclosed positive pair margin ≥6×10⁻¹⁶ and wall clearance ≥0.0364466094 to [−3.89,3.89]².

## How the real preflight works

**Adaptive integer cover** (`cover.py`). Cover all centers in [−3.5,3.5]²: any legal center actually lies within ±3.39 by its inscribed disk. Cells are closed; touching or ambiguous boxes are kept. First bound the occupied disk against the original oriented rectangle by overestimating both local distances; if the squared upper distance to the obstacle is strictly below ¼, discard that prospective disk. For every remaining cell and conservative quarter-turn bearing interval, prove overlap using strict projections on *both axes of both squares*, or a wall violation. For a fixed axis n sampled to coefficients Q=10⁶, source centers rounded to units 1/G (G=2²⁴), and cell half-side R/G, the dot-product upper guard 24G+4Q+2R safely covers normal errors <1/Q, source-center errors <1/G, and the cell's normal-coefficient uncertainty, in units 1/(QG). Moving normals add ceil(Q·δ) times (|dx|+|dy|+2R), for bearing half-width δ. Combined half-support is at least max(1, h_mid−δ), where h=(1+|cos Δ|+|sin Δ|)/2 is 1-Lipschitz. All quantization claims are enclosed using 60-digit interval trig; positivity/negativity tests over center cells use integers. A pose cover is retained for a deletion unless a wall obstruction or an undeleted obstacle is proved. Exact hull-corner distances give a diameter upper. All nine closed by center depth 7, with worst conservative bound 0.928078. No pose-grid sample was promoted to a packing or declared impossible merely from its midpoint.

**Independent common-square replay** (`audit.py`). Uniformly partition the full center square into **256² closed cells**, every quarter turn into **36 closed bearing intervals**, rather than repeating the adaptive pruning. For a center cell of half-side r and angle band ±δ about β, each candidate contains the *same* β-oriented square at the cell midpoint of half-side

    h = (½ − √2 r)/(cos δ + sin δ) > .47051282.

Indeed its projection on either true tile axis is at most h(cos δ+sin δ)+√2r ≤ ½. A common disk of radius ½−√2r and exact static supports cull impossible cells first. A strict overlap between that common sub-square and any retained original unit eliminates the entire center/bearing cell. The independent replayer uses integer projections with outward enclosures: Q=10⁸, J=512, midpoint coordinates in units 1/J, normal-coefficient error <1/Q, so dot error ≤7/Q in [−3.5,3.5]², padded to 8/Q. For each two surviving center cells, the two coordinate discrepancies are no larger than (|dx|+14)/J and (|dy|+14)/J, where each cell half-side is 7/J. Check every possible pair, including two centers within the same cell; compare the exact squared integer upper **strictly** to J².

| Removed source ID | Upper diameter of surviving center region |
|---:|---:|
|4|0.061143|
|5|0.270690|
|10|0.116010|
|21|0.333774|
|41|0.116010|
|42|0.270690|
|44|0.098590|
|45|0.077340|
|46|0.348030|

These are upper bounds, rounded upward in the table, not diameters of actual realizable centers. The largest exact squared upper is **3969/32768 < 1**. The unchanged missing tile lies within a retained cell in every row. The region test is necessary for *all* two-unit placements; it is stronger than failing to find two favorable support contacts.

## Replay

From this directory:
```sh
sh check.sh ../../../s13.csv ../../../local_replay
```

This reproduces the exact fixture, immutable n52's three transports, two independent nine-deletion covers, and their receipts. Dependencies: Python, numpy, mpmath, pandas and the pinned local v20 evaluator. No internet or paid compute. Source SHA-256 `ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616`.

