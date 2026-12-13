# n233: simultaneous marker optimum versus the length actually left in each row

**Scope.** Exact centered 7×7 local-axis unit core, any subset of the remaining 72 centered 11×11 slots, and a complement that is either upright or explicitly charged as off-register. No assumption of contiguous rows. A separate local stack test requires 4×28 canonical uprights but makes no assignment of the other 72 centers. No claim for general n233. No input poses, external data, LP/MILP or construction search.

Replay (Python 3.10+ standard library): `python replay.py /tmp/local_marker233`. Local output proof.json SHA-256 `0e906a4e4ca3da3c5c51097d8a9acf53cb54df6da96200977e08a0ad07f36ff0`. The finite checks take about 2.2 process CPU seconds on one thread.

## Result

* Eight prescribed marker grids: maximum possible minimum credit **13**, achieved at 73 through 93 registered diamonds. Thus marker accounting alone could misleadingly leave room for 238. There is no 238 or 233 construction here.
* Two families of probe **lines** from those grids: actual upright complement plus registered diamonds **at most 224** at W=15.773174593052038, and in fact at every W strictly below W0=8+11/√2. At the wider incumbent with valid adjusted probe phases the relaxation returns 233, including the full 121-diamond register + 112 uprights. The 224 is an upper bound, not a witness.
* Hence at n233 at least **nine** units must be both nonupright and outside that exact register. At exactly nine, every one must lean more than 12° from upright and have both world coordinates within .1804 of half-integers in the centered frame. If all off-register units lean at most 12°, at least **18** of them are needed. This is a necessary filter, not an admission test.
* With four extra canonical seven-rank corner stairs, a directional support inequality additionally blocks two free centers near the same one of 20 transverse post markers. Retaining both nominal radial layers requires at least 12 distinct large phase departures, and another 8 distinct phase or bearing departures, unless their assignments leave the corresponding face.

## 1. Marker accounting

Use world coordinates centered on the box, U=(x+y)/√2, V=(x−y)/√2. A diamond is a unit square at local integer (u,v), aligned with U,V. Its slot is determined by nearest integers. The compulsory set is |u|,|v|≤3, the optional subset is max(|u|,|v|) in {4,5}. Each of the eight 15² grids consists of x=i+(a+b)/2, y=j+(a−b)/2, −7≤i,j≤7. Use independently signed (.225,0), (.125,.055). The first pair repeats twice. Exterior gaps are strictly below 1. Every upright owns one marker per grid after a generic arbitrarily small phase perturbation avoiding its boundaries. No diamond ownership changes under such a perturbation because the slot boundaries are half-integers and the coordinates in U,V are rational multiples of 1/√2.

Give each diamond one credit minus the number of grid markers it covers. On each grid the total number of registered diamonds plus uprights is at most 225 plus aggregate credit. The compulsory vector is (4,4,4,4,−1,−1,−1,−1); the full register gives (1,1,1,1,8,8,8,8). Sum over the **six distinct** grids. Taking every positive-sum optional vector and omitting every negative-sum vector maximizes this linear sum at 78. All 24 positive slots together with the 49 compulsory attain (13,…,13). The 20 zero-sum optional vectors vanish componentwise and the other 28 are strictly negative. Thus exactly 2^20 slot subsets attain the optimal minimum 13. proof.json includes every vector and the three slot classes.

## 2. The stronger resource is a row of disjoint unit chords

Fix horizontal rows y=j±q with −7≤j≤7 and q=.1125. Each sign is a distinct phase family. Outside gaps are strictly below 1, so a generic phase sees every world upright exactly once. On that row delete the diamond cross sections. Each connected gap of length g pays for at most floor(g) full unit chords, not one credit per unowned marker. Disjoint interiors justify this even when endpoints touch. The lines may be perturbed infinitesimally to avoid finitely many coincident boundaries. No probe lies exactly on a diamond-layer center or extreme tip, and floor of each gap can only decrease or stay fixed under sufficiently small perturbations (including at integral lengths). Maintaining all counted strict off-grid chords is therefore safe.

Write D=1/√2. Layer r=u−v has world center y=rD and its transverse slots c=u+v have x=cD. For rD<y<(r+1)D only layers r,r+1 cut the line. Their cross-section half-lengths are (r+1)D−y and y−rD. Sort by c, starting at −W/2 and ending at W/2, and sum the floors of exact gap lengths. Each layer has at most four optional bits once 7×7 is compulsory. Let A,B be adjacent layer masks including compulsory positions, with sentinel empty layers ±11. Set

    edge_r(A,B) = 2|B| + sum of all row gap capacities strictly between layers r and r+1
    best_{r+1}(B) = max_A [best_r(A) + edge_r(A,B)],   best_{−11}(empty)=0.

This enumerates every noncontiguous subset through exactly 3,924 adjacent mask transitions. The two-phase objective's maximum is 448. Width calibration controls using only centered 7,9,11 square registers give 448,442,438 at material, versus 448,442,466 at W=15.7781745930520376 with q=.105. Each row-limit run retains all intermediate maxima and multiplicities, not just its answer. The vertical result is identical by transposing coordinates; the maximizing subsets need not be assumed identical. In fact the 7×7-only mask already attains the numerical 448 limit on both axes.

All endpoints have form (a+b√2+cε)/10^16. The exact floor at ε=0 uses isqrt(2b²) and sign. For ε>0 infinitesimal, subtract one precisely when b=0, a is divisible by 10^16 and c<0. To prove the strict extension, use W=W0−4ε and q=(16−W0)/2+ε. Then W/2+q=8−ε and the exterior gaps are strictly below one. There are finitely many comparisons so the symbolic certificate holds throughout a sufficiently small positive ε interval. Any centered packing at W'<W0 embeds without altering coordinates in a box of this form with sufficiently small ε. This extension concerns the exact centered register, not arbitrary core translations, rotations or deformations.

## 3. Actual obligations for off-grid extras

Write S for the registered diamonds, A for other world-uprights, and E for all remaining units. For a square e of folded tilt θ from world-upright, let c=cosθ,s=sinθ≥0. On a parallel line at offset d from its center, its chord length in the sloping region is ((c+s)/2−|d|)/(cs), and on the plateau it is 1/c. Thus |d|<b=(c+s)/2−cs guarantees a full chord. For each axis define k(e) to count the two phases for which at least one of the probe lines lies strictly inside this radius; count at most one per phase. Using one unit of length for each such chord preserves the preceding upper. For n233 this requires separately on x and y:

    2(|S|+|A|) + Σ_E k(e) ≤ 448,  or equivalently  Σ_E (2−k(e)) ≥ 18.

On each axis, if t=|E|, at least max(0,18−t) extras must have k=0. At t=9 all nine must have k=0 simultaneously on x and y. With z=c+s we have b=(1+z−z²)/2≥(√2−1)/2>.2071. For tilt ≤12° it exceeds .3895 (Taylor bounds in replay.py), more than the maximum .3875 distance to the nearer phase. A square's center is inside the extreme probes on both axes or within the same nearest-grid bound because its wall clearance is ≥.5. To avoid a full chord on both phases its coordinate modulo one must be in [q+b,1−q−b], so its distance to a half-integer is <.1804. The angle/position numbers use the material q; do not silently substitute the strict extension's symbolic phases.

## 4. Separate guard for the frozen 4×28 axial stairs

Here hold the exact 7×7 plus the four upright corner stairs of unit world squares at distances i+.5,j+.5 from their two adjacent walls, i,j≥0, i+j≤6. On each local face let X be the outward radial coordinate, Y transverse, x=X−3.5. Consider any two unheld centers with X≥0, |Y−k√2|≤r on that same face. Use r=.27555 for k=−2,…,2 at arbitrary bearings, and r=.455 for k=−1,0,1 if both local bearings are within 5° of the diagonal register. The nearest post has center (x,Y)=(H+1/√2,k√2), where H=(W−8)/√2−3.5<1.996465. No free center can be beyond the post's X coordinate: there the two world wall distances sum to less than 7, putting it in the closed staircase. The transverse windows are inside the core span. Write y_i=Y_i−k√2 and order x1≤x2.

**Inner wall.** For the inner square at angle α with c=cosα and s=|sinα|, the full inward vertex has radial reach (c+s)/2 and transverse displacement (c−s)/2. Even near a core corner at least l=.396 transverse displacement is available to either side in the unrestricted case, or l=.5 in the near-diagonal case. Interpolating back on the supporting edge if necessary gives x1≥h=min((c+s)/2,(.5+l s)/c). The code uses a lower bound on h. This explicitly handles finite core ends, not an infinite flat wall assumption.

**Signed propagation.** A separating normal (C,S) for the pair and (D,T) for the outer square and post can be chosen with C,D≥0 because 2r<1, r<1 and each true unit-pair SAT radius is ≥1. Let R=(1+|cos(α−β)|+|sin(α−β)|)/2 for the two unheld squares. The necessary inequalities are

    C(x2−x1)+S(y2−y1) ≥ R,
    D(H−x2)−T y2 ≥ Q.

For a normal of the outer square, Q≥.5 after subtracting the post-center offset D/√2 because the post itself has support (|D|∨|T|)/√2. Use the relaxed .5 even on the transverse normal. For a post normal use (D,T)=(1,±1), Q=cosβ. This implies x2≤H; either D=0 branch is itself impossible. Eliminating the positions requires

    D R + C Q − C D(H−h) − r(D|S|+|C T−D S|) ≤ 0.

The signed last term is crucial: y2 cannot simultaneously supply opposite favors to the two contact normals. Individual impossibility also follows if R>C(H−h)+2r|S| or Q>D(H−h)+r|T|. The verifier splits the two independent half-angle tangent intervals, reflecting the transverse direction so β≥0 and considering both signs for α. Trig bounds from (1−t²)/(1+t²),2t/(1+t²) use integer scale 10^9 and outward rounding. Each leaf excludes all 16 normal pairs by a strictly positive lower bound on at least one of the three tests. The unrestricted certificate has 139,864 leaves and the near-diagonal one 1,977. The reduced inequality diagnostic at r=.275555 is not a feasibility claim.

Thus at most one center may occupy each such transverse band per face. For a hypothetical reassignment indexed by the two original layers X=4,5, at each nominal Y=0 one member must leave by >.27555; at Y=±3 one must leave by >.10397 (nearest marker ±2√2). Across four faces these are 12 distinct pairs. At Y=±1 one must leave by >.04078 or at least one bearing must move by >5° relative to the diagonal register, in 8 more pairs. A change to the opposite face also counts as leaving its assignment. These tests are position and inventory screens, not a universal bound on all possible 72-unit reassignments.

