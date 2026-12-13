# n318 | The cost of the four physical turns

**No n318 in these charts.** The shortest obstruction needs only three
positions per arm, not a closed ring: 12 guarded anchors force more than
six units of empty area even inside side 18. Consequently merely changing
the other 306 poses, even to arbitrary centers and bearings, cannot meet
the target while all 12 neighborhoods remain occupied. This is not a
general lower bound on n318.

From the G9 directory:

    python -B autoresearch/temp8/dotty_1/astra63_cyclebound318/replay.py /tmp/check318.json
    cmp /tmp/check318.json autoresearch/temp8/dotty_1/astra63_cyclebound318/proof.json

Standalone bounds: `python -B autoresearch/temp8/dotty_1/astra63_cyclebound318/theorem.py`
(standard Python rational arithmetic, no witnesses, solver or LP).
The full replay also needs the two sibling cycle CSVs and pinned v20
readers in the receipt. No S13 or outside poses used.

## Results and exact frame

Work relative to the center of the box and write R=√82. Oblique axes are
at θ=−atan(1/9); world (X,Y)=(9U+V,9V−U)/R. In the bottom arm carrier
j=0,…,15 has center (j−7.5−e,−8.5+S_j). Rotate by successive quarter
turns for the other arms. The reference cumulative slip schedule is

    B = [0,0,.5,.5,1,1,1,1,1.5,1.5,1.5,1.5,1,1,1].

Nominal carriers have sides parallel to (U,V). The closed motif has e=0;
the broken control has e=1/32. The step from j=15 to the first of the
next arm is (1+e,−e). The next start is one of 64 carriers, **not** an
independent endpoint. All bounds below use the larger side 18.

| Restrictions on retained roles | Other squares | Total upper |
| --- | --- | ---: |
| j=0,1,13 each arm, independent guarded poses | all placements and bearings | 317 |
| j=0,1,13,14,15 each arm, independent guarded poses | same | 315 |
| Exact carriers, independent signed half-step schedules under B | same | 304 closed, 303 broken |
| Exact carriers, prescribed B | same | 302 closed, 301 broken |

`replay.py` reconstructs and checks both sibling nominal witnesses. Their
oblique labels are recovered at 1/32 resolution; rounding proposes,
but does not certify, the labels. Independent rational same-frame and
interval mixed-frame SAT, walls, and equality of the 64 ideal carriers
are checked. The nominal closed count is **64+186+36=286**; broken
**64+177+36=277** at side 17.991992. The padded files separately pass
every pair and wall plus all four v20 readers at 17.9919953983984.
Exact-cycle upper bounds describe ideal carriers, not arbitrary padded
coordinates. The padded controls are within the guarded anchor charts.
The +9 is a matched count difference, not a score gain.

## 1. Twelve guarded positions already exclude the target

Retain j=0,1,13 at the reference B on each arm. Allow every anchor its
own e∈[0,1/32], **plus** independent ±.01 in U,V and ±.01 rad from
its prescribed orientation modulo π/2. For the 20-role check add
j=14,15. There is no assumed connectivity or restriction on the other
centers and angles.

For nominal center (a−e,b), the anchor is contained in the rectangle

    [a−.515−1/32, a+.515] × [b−.515, b+.515]

and contains the protected rectangle

    [a−.48, a+.48−1/32] × [b−.48, b+.48].

Indeed .01+.5(1+.01)≤.515 and (.48+.01)(1+.01)<.5. Use the
quarter-turn images of these rectangles for all four arms.

Consider bottom wall wedges l≤U≤r, (U−81.49)/9≤V≤t:

    left                (l,r,t) = (−7.93,−6.35,−9.02)
    right, 12 anchors              ( 5.24, 5.73,−8.02)
    right, 20 anchors              ( 5.35, 7.90,−8.02)

All are inside the side-18 box. Each lies strictly within the sector
−V>|U|, so rotations cannot double-count any wedge. The outer rectangles
of the retained anchors miss the wedges. For any *other* square to reach
one, its center (u,v) must be within .708 in each coordinate of a point
there. It also satisfies 9u+v≥−77 and 9v−u≥−77 from its inscribed
radius-.5 disk, since 8.5R<77.

`wedge_check` encloses those candidate centers, splits u into closed
slices of width ≤.001, and applies the lower wall bound on v. In every
slice the entire center rectangle is at distance strictly below .5
from a single protected anchor rectangle. This is a sufficient collision
with the inscribed disk; the maximum distance occurs at a corner,
bounded by the separate maximum axis distances. No angular sampling.
The largest squared-distance bound across both 12-role wedges is
3802/15625 < 1/4.

Thus the total empty area, by integrating the linear lower edges, is
at least 54581/9000 = 6.064555… with 12 anchors, or 74471/9000 =
8.274555… with 20. Subtract from 324 before taking the integer floor.

## 2. Interior area and the broken-turn control

Now use the ideal ring. In each arm independently take half-integral
S_j≤B_j, steps |S_{j+1}−S_j|≤.5, fixed j=0,1,13,14,15 at B_j, and
enforce all four walls. Negative shifts down to −.5 are included; −1
already violates the bottom wall. The common e is 0 or 1/32 as above.

The j-th bottom carrier occupies column [−8+j−e,−7+j−e] from
V=−9+S_j to V=−8+S_j. Neighboring columns share at least half a face.
At the bottom-right corner the last bottom and first right carriers
leave a gap [8−e,8] with −8≤V≤−7−e. Even in the broken case no
free square touches the crossbar in that gap at V=−7.5. Otherwise
for a touched point p and the square's center q, convexity gives an
inscribed disk of radius 1/16 at (7p+q)/8. This disk lies in the
vertical overlap range (.708/8+1/16 < .5−1/32) but its diameter .125
exceeds the gap width. It must intersect a carrier. The four crossbars
are consequently valid separators, not extra units or fictitious area.

Partition into the central [−6.5,6.5]², four side strips and four corners.
A free square's interior cannot cross a carrier or crossbar. It is
therefore wholly inside or wholly outside, up to measure-zero boundary.
In the bottom strip |U|≤6.5 the inner part above the staircase and
below V=−6.5 has height 1.5−S_j. Integrating gives **21−e−ΣS_j**:
the two omitted left fragments have zero shift, and the two omitted
right fragments have unit shift totaling length 1.5−e. In the adjoining
corner U≥6.5, V≤−6.5, the interior is [6.5,8]×[−7,−6.5] plus the
sliver [8−e,8]×[−7.5,−7], area .75+.5e. These partitions match at
their edges; shared faces and the four blocked crossbars separate
the two sides everywhere. The total cavity area is therefore

    A = 169 + Σ_arms (21−e−Σ_j S_j + .75+.5e)
      = 256 − 2e − Σ_arms,j S_j.

For B this is 194 closed, 193.9375 broken. The 1/32 corner must not
be rounded up. The argument only charges unit area inside, with no
assumption about the orientation or phase of those seats.

## 3. Exterior centers: a necessary pitch for arbitrary bearings

No exterior center fits a corner. In the bottom-right corner the
disk-wall condition implies V>−7.84. To the left of U=8−e this leaves
only a carrier or the inner side. The gap cannot hold a radius-.5 disk,
and the right arm covers U∈[8,9] at these heights. To pass to its right
would require U≥9.5, contradicting 9U+V≤77.

Thus in a bottom-arm exterior column the center must have

    (U−77)/9 ≤ V ≤ −9.5+S_j.

Using Y=(9V−U)/R and the true wall Y≥−8.5, the possible upper bound on
Y+8.5 at the left endpoint is negative for j=0,1,13,14,15. It is <.222
for j=2,3,7 and <.553 for j=4…6,8…12, checked at the largest S_j=B_j.

For two bottom exterior seats, let α be the upper one's world bearing
and β the lower one's; put h(t)=(|cos t|+|sin t|−1)/2. If the upper seat
is in a low column (j=2,3,7), the disks alone require horizontal pitch
>.925. Otherwise improve the upper envelope by c h(α−θ), c=9/R.
Indeed the top V vertex reaches .5+h(α−θ) above the center. A violation
of V≤−9.5+B_j−h(α−θ) would force S_j=B_j since h≤.208 and shifts are
half integral. The vertex lies in that column or an immediate neighbor,
whose shift is at most B_j in the stated columns and at least B_j−.5.
Its height would be strictly above that carrier's bottom and below its
top, forcing an overlap (also by continuity at a column seam). The lower
seat independently pays h(β) against the world wall. So

    ΔY ≤ .553 − c h(α−θ) − h(β).

The function h is subadditive on angles modulo π/2: folded distance
satisfies the triangle inequality and h on [0,π/4] is concave, increasing
and zero at zero (extend constantly past π/4). If |ΔX|≤.925, a separating
normal with absolute components u,v from either square, bearing λ, would
therefore require

    1 ≤ .925 u + v [.553 − c h(λ−θ) − h(λ)].

Here the SAT threshold 1+h(α−β) pays for changing the missing angle
to λ, using v≤1 and cv≤1. Fold λ to φ∈[0,π/4]. Since .925>.553,
the larger projection is bounded using u=cosφ, v=sinφ. Also
h(λ−θ)≥h(φ−|θ|). `pitch_check` encloses tanφ∈[0,1] with 1,024 closed
rational intervals, using integer square-root enclosures and the identity

    h(φ−|θ|) = ((9+t+|9t−1|)/(R sqrt(1+t²))−1)/2, t=tanφ.

The right side of the necessary inequality is ≤.99148, a contradiction.
Hence every pair on the same exterior arm needs horizontal pitch >.925.

## 4. Paying for the outer strip without claiming it twice

`candidate` encloses each surviving center's local column coordinate.
For either neighbor its vertical distance to the neighbor's material is
bounded above over the candidate V range. The horizontal distance must
then be at least the downward-rounded square root of the remaining
squared disk radius. After this contraction project to an interval
of Z=R X=9U+V. The intervals may overlap; greedily place points at
least 8.375 apart in their **union**, always taking the leftmost option.
This upper-bounds physical counts since .925R>8.375 and the greedy
sequence is componentwise no farther right than any legal ordered list.

For each arm define its charge as ΣS_j minus this outside upper count.
Enumerating the 7,810 wall-admissible closed words and 12,657 broken
words gives minimum charge 4 in either case. Arms can select different
words: summing their bounds needs no independence of actual seats.
Therefore the total is ≤ floor(320−2e−4×4), i.e. 304 or 303. For
the prescribed B the outer cap is 11 per arm, giving the sharper
64 + floor(A) + 44 = 302 or 301. These are upper bounds, not claimed
attainments. They deliberately relax the sibling's interior lattice
and flush-upright wall restrictions.

