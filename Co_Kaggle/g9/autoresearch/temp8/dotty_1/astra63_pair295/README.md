# n295 | Two genuinely off-register units sharing one paid loss

**Stopped at 294, no score or upload.** Even allowing two completely free units, there is no n295 through width 17.70 if any 293 can be assigned injectively to the 374 registered sites below with independent shifts up to ±.030 per coordinate and ±.010 radians. This does **not** close other bank phases, larger displacements, or three or more out-of-chart exceptions. It does not assume the previous solid-column relaxation or an unchanged 120-diamond host.

From Co_Kaggle/g9 run `python -B -m autoresearch.temp8.dotty_1.astra63_pair295.run`. One thread, about 3 CPU s. The script reads only owned n294 geometry, checks input hashes, verifies the embedded clique certificate, enumerates paying hosts, constructs the matched pair menus, and writes six audited controls plus `receipt.json`. The two-exception proof is integer-based and independent of floating contact menus.

## Define the substrate before looking for a pair

Use centered coordinates, nominal C=17.693036, B=C/2. IDs here are **site** IDs, not source row numbers. There are:

* 254 upright possibilities at (sx(B−½−i), sy(B−½−j)), nonnegative integers i,j. At the SE and NW corners require i+j≤12, at NE and SW ≤7. All four banks can be reselected together; individually illegal choices are not counted as paid.
* 120 donor slots with U=(x+y)/√2 from −7 to 7, V=(x−y)/√2 from −3½ to 3½ at step 1, all at 45°. Site ID = zero-based donor row + 80 for these. They too may be omitted and replaced with upright alternatives.

For a 295-set of the proposed kind one can select 293 in-class labels by deferring the two exceptions. Forgetting the exceptions does not remove any conflict among these 293. Each retained label can move and rotate independently; the proof even omits their wall constraints. All centers use a common box origin.

## Integer joint payment certificate

1. **Guaranteed conflicts.** K=10^6. Signed truncation using integer square root fixes reference centers on the micro-grid with Euclidean error ≤√2/K. Hausdorff movement of a held square from that reference, including its rotation, is <√2(.030+1/K)+.010/√2 < .050. Two nominal supports forming a forbidden translation polygon with depth >.100 still overlap after either movement: the two supports of the Minkowski difference in any direction decrease by <.100 together, and the original polygon contains a radius-.100 disk about the origin. The test only needs the original facet normals. Along world axes and diagonals the relevant half-width sums are 1 for like orientations on their own normals, or ½+1/√2 for unlike orientations. The integer test rounds a diagonal projected displacement up using .707107 and that latter width down using 1.207106. In this way 224 guaranteed edges survive. For unperturbed sites a conservative 6-micro combined guard recovers 252 edges, matching the independent SAT test.
2. **All 293-sets.** The stored cover is checked as a disjoint partition of the graph into 294 cliques (including singletons); no solver status is a proof input. Every 293-set has to skip exactly one clique. In every remaining clique choose one label, propagating conflicts and branching on each allowed value exhaustively. An isolated singleton cannot affect other assignments; the 202 ways of omitting one use the unique full solution on the other groups. There are 302 other outcomes, hence 504 distinct 293-sets, with 114–120 diamonds. The nominal graph admits 432: 294 single deletions and 138 more substantial rewrites. A saved 293 control removes sites 54,65,358,372,373 and restores 76,244,245,253. That changes both upright and tilted counts, rather than relabelling a deletion.
3. **Common center domain.** Any new unit at any bearing contains a disk of radius ½. Subdivide [−8.35,8.35]², the full necessary center domain through width 17.70, into 668² closed cells of side .025. For each held reference square, bound the two absolute coordinates of the entire cell in its own frame by u,v. For an axial seat add .0125 to each center offset, and in a diamond frame use .707107 times the absolute sum or difference plus .025 *inside* the product, rounded up. If max(u−½,0)²+max(v−½,0)² < .450² the cell cannot contain a free center: even the .050 movement cannot clear the disk. Cells too far away to check are simply not discarded by that obstacle. For the unperturbed chart replace .450 by .499997. This is a conservative outer cover; surviving a disk test does not imply a feasible square.
4. **No partner.** For each survivor set separately, take the axis-aligned bounding rectangle of **all** cells remaining, including their outer faces. Even if a different legal host motion were used for each center, the largest squared diameter is .661250. Thus two unit centers cannot be distance ≥1 apart. 332/504 have any surviving cells; none can have a pair. With no host movement the corresponding squared bound is .320000 and all 138 nominal rewrites have empty domain, not even one free center. The four suggested source rows 230,245,222,237, removed one at a time, had guarded squared diameter ≤.070625: the panel interior is a particularly narrow test. Maximizers include single deletions at sites 199 and 200, which motivates the independent physical checks below.

## Physical receiver test and matched controls

Site 199 is (6.346518,5.346518), 200 is its transpose. From the intact 294, release 199. Generate actual contact intersections using the unit-square Minkowski obstacles of its held neighbors for both signs of 2°,4°,6.5°,12°,24°,38°. Keep those within ±.6 in x and y, with at least two active neighbors, and check against all 294: only the paid label may conflict. Repeat identically at 200. Only 2° and 4° yielded accepted vertices in this finite menu: four per sign per angle at each location. Every single return is off class and consumes exactly one horizontal and one vertical upright place, leaving 173 on both axes at probe phases −.145,0,+.145.

Use all eight positive candidates at 199 against eight negative (opposite) or positive (same) either at the same receiver or at 200. Test mutual SAT before any projection claim. The independent arm pays two distinct labels and is the cost control, not a way to count the 295th.

| Pair | Compatible | Largest signed SAT gap | Paid result |
|---|---:|---:|---|
| 199 / 199 opposite | 0/64 | −.97909821 | singles only |
| 199 / 199 same | 0/64 | −.94543795 | singles only |
| 199 / 200 opposite | 52/64 | +.05829527 | 120 diamonds + 172 upright + 2 = 294 |
| 199 / 200 same | 61/64 | +.09067528 | 120 diamonds + 172 upright + 2 = 294 |

For all 113 compatible pairs, actual tilted chords at x=t+δ and y=t+δ (t=−8…8, δ=−.145,0,+.145) leave 172 summed upright gap floors along each orientation, not the required 173. Those floating checks are diagnostics; the integer proof does not depend on them. Shared arms cannot be counted from their two legal singles.

Control files: intact 294, rewired 293, both signs returned separately at 199 (294 each), and both two-debit arms (294 each). Every control passes nominal all-pair and wall checks, then positive-margin validation after multiplying centers only by 1.0000002 in lower-left coordinates and adding .000001. All sides remain unit; decimal, Python, pandas default and pandas round-trip v20 paths give box side 17.6930393386072 below 17.693042929357346. The 295th unit is absent. No fit or recovery search was launched.

