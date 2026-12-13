# n207: the shared center after paying the fifth shoulder

From the G9 directory run `python -B autoresearch/temp8/dotty_1/astra63_asymbound207/replay.py /tmp/check207.json`
and compare with `proof.json`. Single thread, C++17, pinned sibling controls,
pandas and pinned v20 readers. No optimizer, LP status or outside poses used.

## Result and what is counted

Both sibling controls carry 206 physical units at 14.875955775190598:
168 upright and 19+19 tilted in the balanced control or 18+20 in the
asymmetric one. Neither pays #201. Simply restoring the full upright
centered at (5.5000021,9.3759558751906) collides with #52 and #113 in
both: SAT deficits ≈.06498 and .02462. The original 206 controls and
both **205** controls made by paying #201 and removing only those two
collisions pass all-pairs interval SAT, walls and all four v20 readers.
Full-precision assignments follow from those edits to the pinned CSVs.
The paid inventories are 169+18+18 and 169+17+19, respectively.

Now allow all of the following simultaneously, as separate charts around
each sibling control. Use zero-based original n207 labels, inserting the
missing label #201 with reference (5.5,9.375953).

* 198 units excluding the following nine: independent ±.0005 x,y and
  ±.0005 rad from their saved positions and bearings.
* Five shoulders #44,104,120,128,201: independent ±.45002 x,y from
  reference centers and **arbitrary bearings**.
* Tips #52,59,113,121: replace them by entirely new units with arbitrary
  centers and bearings **anywhere in the box**. No sign, side, incidence,
  contact or identity condition on their replacements.

At relaxed W=14.875961 (material 14.875960371555593), at most three such
tips can coexist with the other 203. Thus the paid control has a verified
lower 205 and upper 206. This is not a paid 206 construction, nor an upper
bound on general n207. Both nominal angle inventories give the same obstruction:
changing #59 alone is insufficient even when all nine bearings and four
whole placements are reconsidered. A successful construction needs a change
outside the two stated neighborhoods.

## 1. Why a corner survives arbitrary rotation of the shoulder

Use orthogonal local coordinates pointing into the open channel. For
#44,104,201 they are (+x,−y); for #120,128 they are (−x,+y), relative
to the shoulder reference center. Each shoulder has two distinct exterior
stops, centered near (−1,0) and (0,−1). Their global IDs in that order:

    44: 35,195    104: 202,95    120: 119,112    128: 112,58    201: 195,202

The replay checks each residual <.00002 per coordinate and zero nominal
bearing. Since the shifted stop contains a concentric upright of half-width
.5/1.0005, it contains a fixed nominal post of half-width h=.4992 at
the exact stop position (.5/1.0005−.00052>.4992). Write η=.5−h=.0008.

The variable shoulder center (a,b) has both components bounded by
d=.45002 in absolute value. Each exceeds −.148: its inscribed upright of
half-width .35355 and either stop force a separation ≥.85275 on the
corresponding axis. Exchange the local coordinates if necessary, so the
shoulder normals are n=(c,s), m=(−s,c) with 0≤s≤c and c²+s²=1.
Put δ=(c+s−1)/2. The support sum on either of the shoulder normals is
R=.5+h(c+s).

**First stop.** SAT against (−1,0) requires either

    a ≥ δ−η,       or       ca+sb ≥ R−c = (1−c+s)/2 − η(c+s).

The transverse axis cannot separate. The signed m branch s a−c b
would need ≥R−s≥.5−2η but is bounded by sqrt(d²+.148²)<.498.
The opposite sign of m is ≤d; n has positive projection. Both remaining
possibilities imply a ≥ (1−c)/(2c)−2η ≥ −2η: for the first use
c(c+s)≥1; for the second use b≤d<.5.

**Second stop.** Against (0,−1) the remaining alternatives are

    b ≥ δ−η,       cb−sa ≥ R−c,       or       ca+sb ≥ R−s.

As before the unused world axis is too short and neither negative
projection can reach R. These alternatives imply
b ≥ δ−η(1+3s/c) ≥ −4η. For the middle use a≥−2η and (1−c+s)/2≥δ.
For the last use .5−a≥.5−d>2η, giving sb≥(1−s)/2≥sδ;
s=0 would make that alternative impossible. Combining the first and
second stops also gives ca+sb ≥ δ−2.5η(c+s): if separation on the first
stop uses n this is direct; otherwise a≥δ−η and c+4s≤2.5(c+s).

**Protected material.** The entire fixed square [l,r]²=[.123,.497]²
in these local coordinates lies strictly inside the actual moving unit.
For p in it, n·(p−(a,b)) lies between −√2(d−l) and
.5−(.5−r−2.5η)(c+s), both strictly inside ±.5. Upper bounds on the
two remaining signed projections are

    m:   c(r−δ+η) + s(d−l+3η)
    −m:  s(r−(1−c)/(2c)+2η) + c(d−l).

The exact interval replay bounds these by .497965 and .494390 across
1,572 contiguous angular cells on [0,.786], including π/4. The square is
unchanged by exchanging coordinates. This proof supplies two independent
necessary conditions per shoulder: (i) a mobile upright proxy of side
.7071, centered in [−.004,.454]² in the local frame, with actual center
separation ≥1 from other units, and (ii) a fixed protected patch of side
.374 centered at (.31,.31). The patch is not charged as another unit.
The proof never requires the moving shoulder to stay upright.

## 2. Continuous all-angle receiving test

`verifier.py` encloses trig and rotations with integers at scale 10^24.
Machin's formula and alternating arctan remainders enclose π/2; cos through
degree 24 and sin through 25 on [−1,1] have first omitted term below 10^−24.
There are 64 closed angle bins modulo π/2 for each free unit, half-width
π/256<.012272. Cartesian boxes start as the full center domain [.5,W−.5]²
tiled in closed cells of side ≤.25. No cell can hold two centers, because
unit squares contain radius-.5 disks. No grid center or representative
bearing is assumed to be the actual pose.

For square side lengths a,b the SAT threshold on the first square's
normal is a/2+b H(Δ), H(z)=(|cos z|+|sin z|)/2. Fold the nominal
bearing difference into [0,π/4], subtract both angular radii and clamp to
zero. H there gives a valid lower support since angular distance modulo
π/2 is 1-Lipschitz. Walls use H at the bin center minus .013. On each
of the two nominal normals, maxp computes the maximum absolute midpoint
projection plus the two box half-width contributions. If their bounds
are A,B and the normal may turn by at most t, the maximum on either
true normal is at most max(A,B)+t min(A,B), by |sin t|≤t. The threshold
is weakened by 48 microunits: the normal components and nominal centers
are rounded to within 1 microunit, each relative coordinate is less than
15 units, the center error costs <2, the normal error <30, and the two
floors plus rotation correction are covered by the remaining slack.

`verify.cpp` discards a bearing bin only when walls fail or no separating
normal is possible against an obstacle. Its disk contraction uses the
maximum complementary-axis difference and a downward-checked integer
square root, forcing a distance only when the opposite ordering cannot
work. Extra 2-microunit slack covers rounded held centers. Virtual patches
are not disk constraints. A pair of new boxes uses both true sets of axes;
angular pairs below the allowed circular index distance remain possible.
Conservative rejection can lose sharpness, not a feasible placement.

## 3. Paying for simultaneous rather than separate seats

The coarse screen leaves 42 boxes per arm. Group boxes by a bounding
rectangle of diameter strictly less than 1; each class supplies at most
one center. The DFS chooses a highest remaining class and candidate,
then considers every lower-class continuation still compatible. This
covers every unordered placement. Disk and SAT propagation preserve
necessary conditions only. Each surviving quartet recursively splits
the widest Cartesian interval into closed halves, with the angular
masks preserved. The 1,000-microunit resolution and 500,000-call limit
are **failure exits**, not evidence; the receipt requires no survivors.

Both arms give 4,836 DFS nodes and 3,233 complete coarse quartets.
The balanced refinement closes after 142,977 calls and the asymmetric
after 144,535, both with zero unresolved leaves. No proxy or solver result
counts as a legal score candidate.
