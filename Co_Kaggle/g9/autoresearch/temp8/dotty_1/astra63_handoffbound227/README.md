# n227: eight bridge loads, double crossings and the price of changing four braces

**Scoped negative, not an unrestricted bound.** No improved n227. In a centered
box of side W ≤ 15.558626 (outward from the requested 15.558625652325179),
each row below is independently obstructed. It suffices to keep its three
middle units, two end posts and four counted rails to the walls, 28 distinct
roles. The other 199 may be omitted in a row proof. IDs are zero-based in
the pinned local Submission 13 n227. The free list for the *union* of proofs
has 59 roles, including #57,65,71, entirely uncharged: moving, repurposing or
even deleting all 59 cannot remove a bridge. No assumption of symmetry,
common tilt, a fixed nearest neighbor graph, or rigidity at the corners.

| Row | NW end, three intervening units, SE end | Lower excess in projected distance |
|:--:|:--|--:|
| 1 | 88,187,177,167,157 | .005492 |
| 2 | 198,188,178,168,159 | .003747 |
| 3 | 199,189,179,180,170 | .005053 |
| 4 | 201,191,181,171,161 | .005492 |
| 5 | 202,192,182,172,163 | .005492 |
| 6 | 203,204,194,184,174 | .000741 |
| 7 | 205,195,185,175,165 | .003747 |
| 8 | 206,196,186,176,52 | .004583 |

Motion limits relative to source, independent per role and coordinate:

* Rail posts other than the two ends: ±.08 xy, **any angle**.
* End posts: ±.02 xy, within .0001 rad of upright modulo a quarter turn.
* Middle three in rows 2 and 7: ±.05 xy, **any angle**.
* Middle three otherwise: ±.010 xy, ±.010 rad from −.591250669190036,
  except #204 with ±.005 xy, ±.003 rad in the primary row 6 proof.

Wider row 6 test: allowing #204 the same .010 limits as the other two,
survival requires switching to the x separator at #203, with
Δx204 > .00237, Δy204 > .00241, 5Δx204+Δy204 > .0217, and
Δangle204 ≤ .0021875 rad. These joint prerequisites do not exhibit a
feasible placement. The replay covers the angular range with 64 closed
intervals. Each failed interval is rejected by an actual distance deficit;
39 remaining outer intervals give the necessary movement limits.

## How the wall and bridge bounds work

Take T=15.558626 throughout, since a narrower packing also fits in T.
The chord of a unit square at transverse offset |t| ≤ .207 has length at
least 1 at **every** bearing. For a folded angle with c=cos, s=sin,
0≤s≤c, the limiting offset is (c+s)/2−cs, at least √.5−.5. This
follows by clipping the sloped sides (or considering the central plateau)
and minimizing in c+s. Each rail is crossed by the horizontal or vertical
line through its actual end center. Its other posts have the requisite
transverse offsets, and their projections onto the line are in their
chords and strictly ordered. Each end post contains the axis square of
side z=.9999, since z(1+.0001)<1.

Let l,u,r,b count, respectively, the left and upper NW rails and right and
lower SE rails, including the end in both of its rails. The verifier
discovers each rail from the actual source coordinates. Always l+r=13 and
u+b=14. The NW end's insquare southeast corner reaches at least as far
inward as P=(−T/2+l−1+z,T/2−u+1−z); the SE end has the reversed bound
Q=(T/2−r+1−z,−T/2+b−1+z). Thus

    Q−P = (T−13+2(1−z), 14−T−2(1−z)),    L=|Q−P| < 2.996253.

Writing E=(Q−P)/L and G its +90° rotation, the row 2 and 7 middle centers
project strictly between P and Q, with absolute transverse offsets below
.201 and .160. The line immediately beyond P or Q enters its end insquare
(the opposite faces are strictly clear). Three disjoint unit chords would
have to fit in L<3, impossible.

For the other rows let e_i=c_i E+s_i G be a middle unit's positive local
normal, m_i=s_i/c_i, and t_i=G·(center_i−P). Every necessary neighboring
pair is tested against *all* its separating axes. The orthogonal normals
and reversed signs fail by interval projection bounds. The two possible
positive normals on an internal contact i→j give lower bounds after
division by c_i or c_j and summing along E. Baseline contribution is

    Σ_i 1/c_i.

For an internal contact set D=m_i−m_j. After telescoping the transverse
terms the surplus for separator e_i or e_j, respectively, is

    c_j |D|/2 + D(s_j/2−t_j),    c_i |D|/2 + D(−s_i/2−t_i).

Indeed divide the usual support
(1+cos(θ_i−θ_j)+|sin(θ_i−θ_j)|)/2 by the selected c, and regroup.
Taking a conservative lower bound over *both* options and all positions
and bearings charges the possible losses, including the nonzero charge
between #179 and #180. No other pair is needed for an obstruction;
additional all-pair constraints can only strengthen it.

An end contact may instead use the end insquare's x or y normal. Let
(C,−S)=e_i in world coordinates, and (X,Y) point from P to the first
middle center, or from the last middle center to Q. An x separator
requires X≥(C+S)/2. A y separator requires −Y≥(C+S)/2. Relative to the
usual e_i bound the corresponding losses, divided by c_i, are bounded by

    S(Y−(C−S)/2)/c_i,    C((C−S)/2−X)/c_i.

Charge the largest of zero and the possible alternatives. This explicitly
allows the close #204/203 and #176/52 switches. Excess in the table is a
lower bound on the resulting sum minus L. All tests are integer outward
intervals at 10^−24 with the pinned trigonometric verifier.

## Why a minimum release must jump, not merely turn

Exactly 14 roles per row are private and 14 shared. Each pair of rows has
two distinct common posts, one on each hand. No label occurs in three.
This is the complete eight-vertex graph with doubled edges. A departure
from the chart must hit every row. If only four chart roles depart, each
must cover two rows: a perfect matching with one chosen hand per edge.
There are 7×5×3×1×2^4 = **1,680** such choices. The proof concerns
retained slots, not labels assigned arbitrarily after a replacement.

Each such post has four mandatory cardinal neighbors at offsets within
.000001 per coordinate of the four unit-axis directions. Each shares a
row with that post and therefore cannot be another selected matching
post. If the post's center moves distance r≤.18, both original rail
chords still work (.18+.02+.000001<.207). For .18≤r≤1.23 at least one
neighbor center has distance no more than

    sqrt(1+r²−1.414 r) + 1.415(.080001) < 1

by choosing the nearest cardinal direction and checking the endpoints of
the convex quadratic. This overlaps the two in-disks at every angle.
Thus four actual replacements with all other chart roles kept must leave
the original crossings, **each by more than 1.23**. This is not a claim
that such a four-seat exchange exists, or a restriction if more roles
move. A vacated slot need not be physically refilled there.

## Paid, hard counterfactual at a wider control width

The matching budget is not the physical budget. For every selected brace
use either angle ±.010 rad. Move its center by (.004975,−.004975) on the
SE hand or the opposite on NW. Pay the horizontal and vertical rays from
that brace to their two walls by .009950 outward, simultaneously, summing
both components when they meet. Finally dilate all centers by 1.000051.
All 56 individual choices fit, both signs. With four changes:

* 168 of 1,680 matching assignments fit at the **control** width 15.585
  for every one of their 16 sign patterns.
* The other 1,512 each have a collision between actual upright ray seats,
  independent of all four signs. Example [158,210,164,215] has four such
  clashes (#102/110, #111/116, #16/130, #131/140).
* [20,115,152,211] gives a hard, paid mixed 227 at 15.584269412133447,
  **worse** than S13. It is not a proposed score gain or a chart escape.
  The padded reference is 15.563628565050308. Both pass 25,651 pairs,
  walls and all four pinned local v20 readers.

The discrete transfer test uses the same rounded output coordinates as
the control. It audits both signs independently on each possible pair.
Only 740 source-near pairs need direct checks per assignment: any pair
with a coordinate distance above 1.45 remains farther than √2 after
≤.011 movement per coordinate. All successful quadruples and the rejection
histogram are in proof.json. No generic fitter or external poses.

## Replay

From Co_Kaggle/g9:

    D=autoresearch/temp8/dotty_1/astra63_handoffbound227
    python -B "$D/replay.py" /tmp/handoffbound227.json
    cmp /tmp/handoffbound227.json "$D/proof.json"

Deterministic, no RNG, one local process. Reference replay: 3.64 CPU s,
peak RSS 65,700 KiB. SHA-256 for proof.json:
e0d15ab16e308805278e7c85674c4c6c9214a1dd5424fb752acefd02422cfdce.

