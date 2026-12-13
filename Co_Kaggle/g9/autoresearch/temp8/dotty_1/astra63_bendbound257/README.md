# n257: how many seats remain after a sliding two-grain bend?

**A bound on a continuous family, not a narrower packing.** At width at
most 16.530534 (rounded out from 16.530533905932784), use a solid oblique
arm of m×r seats and a second of n×s seats. The two arms have independent
bearings, can hinge anywhere in the box and can slide past the junction
by the entire width of the first arm. The remainder are near-uprights
anywhere. The certified TOTAL count ceilings are:

    arms         oblique   both tangents .5–1   both tangents .25–1
    9×5 + 8×5        85           251                   254
    9×4 + 8×6        84           250                   254
    9×5 + 7×6        87           252                   254

Thus the 85-seat design in the first slope range must either break the
arm hypotheses or pay **at least six** additional non-upright seats to
reach 257. This follows by simply removing all extra non-uprights from
any putative 257 before applying the bound. The 84- and 87-seat versions
need at least seven and five respectively. The wider slope range still
requires at least three. These numbers are necessary, not sufficient;
they are not bounds on staggered, perforated or arbitrary multi-bank
arrangements. Nothing assumes the 85 count is mandatory or that all
possible shoulder pockets can be filled independently.

## Exact family

The box is centered. Let c(t)=1/√(1+t²), s(t)=t c(t). Use any hinge Q and
two independently chosen tangents t,u as in the table. The first rectangle
starts at Q and extends m in direction e=(c(t),s(t)) and r in direction
f=(−s(t),c(t)). Its tile centers are at Q+(i+.5)e+(j+.5)f. The second starts
at Q'=Q+d f, 0≤d≤r. It uses n along e'=(-s(u),-c(u)) and s along
f'=(-c(u),s(u)). This is the reflection of a right-handed layout by
(x,y)→(−y,−x). The angles of the two populations are arctan(t) and
−arctan(u) modulo π/2. For t,u≤1 both e' and f' have nonpositive dot
product with e. The arms lie on opposite sides of the common supporting
line through Q and Q' and meet at least at Q'. The sweeps include the
straight limit but do not require a fixed phase, register or shear.

Each arm tile may additionally drift independently ±.000025 in each world
coordinate and ±.00003 radians about its nominal bearing. The nominal tile
and true tile are within E=.00005 in each coordinate: rotation displacement
is at most √.5 times the angular change. Thus nominal vertices must lie
inside the box enlarged by E on each wall. Each near-upright, within
.00009 radians of an axis, contains an axial square of side .9999.
Shrinking that square by E on all four sides leaves side z=.9998. Its
open interior cannot hit even the nominal arm rectangles: any intersection
would put an actual point of an arm strictly inside the .9999 square.
This argument covers nominal internal tile seams and allows small real
gaps; treating the physical array as exactly solid is unnecessary.

## Two count tests

Use 16 probes in each direction, pitch .999790 and shifts from
±.232900, 0, ±.100000. The end clearances and pitch are strictly under z,
so every z-square meets a probe in its interior for every chosen shift.
For the wider source control only, change ±.232900 to ±.230400. Along a
line, remove the guaranteed occupied portions of BOTH arms. Sum
floor(gap length / z) separately over every remaining open gap including
both end gaps. Summing over the 16 probes gives an upper bound because
one hit of an upright requires the full length z in a single gap. Taking
the minimum over the ten probe families works for each entire parameter
box; none of the bank capacities is counted twice.

For the three calibrated cases there is a second, stronger test. Choose
one vertical and one horizontal phase. Build nodes for their gaps, with
source and sink capacities the respective gap floors. Connect two gaps
by a unit edge only if a common probe crossing lies strictly in both. Each
upright needs a crossing, and no crossing can lie strictly inside two
uprights. Every legal layout therefore induces a flow. The replay verifies
the residual cut capacity directly for all 25 phase pairs. This also
illustrates why independent row and column budgets can overstate payment.

    test                                  hard     pool   gap floors   paired
    actual n257, W rounded to 16.535534    257      257       257        257
    same arm register, W=16.530534          —       257       245        233
    new sliding bend, W=16.530534          232      256       246        240

The three numbers on the right include both arms. Pooling gap lengths
before flooring misses the entire loss in the second row. The 233 ceiling
is only for that particular near-register; it is not the first table's
continuous theorem. The new bend has Q=(1,−1.6), d=.3, t=.75 and u=.8,
and uses the first dimensions. The physical calibration places corner
seats in successive Manhattan ranks and expands centers by 1.0000002.
Its 147 real axial seats and 85 tilted seats pass the four pinned readers
at width 16.530523106104 rounded up. The nominal hinge is not just the
old 45° register. The calibration is a lower witness, not a claimed tight
optimum. Only the n257 rows of Submission 13 are used; both actual layouts
are checked by directed-interval SAT (32,896 and 26,796 pairs) and wall
tests before certifying chart membership and capacity.

## Continuous proof and replay

From Co_Kaggle/g9:

    python -B autoresearch/temp8/dotty_1/astra63_bendbound257/replay.py /tmp/bend257.json
    cmp /tmp/bend257.json autoresearch/temp8/dotty_1/astra63_bendbound257/proof.json

Needs g++ and the pinned local metric environment; assertions must be on.
The script checks controls, gap tables and a deterministic five-dimensional
interval subdivision in bend.cpp. The latter uses only the first test
(gap floors), never the more expensive flow relaxation or solver status.
Costs about 21 single-core CPU seconds here.

Coordinates, slopes and shifts in the subdivision use integer units 10^−6;
intervals include all real parameters between endpoints. Basic trig bounds
use integer square roots rounded down plus one in the denominator:
the resulting c,s lower bounds miss by less than two grid steps.
A positive linear combination of cos and sin is concave in the angle, so
the needed lower support of each far corner is bounded at the endpoints.
The wall test contracts Q using the rightmost and highest corners of arm
one and the leftmost and lowest of arm two, conservatively enclosing
d f by independent intervals.

For example, near the first arm in local world coordinates X=x−Qx,
Y=y−Qy, the exact strip tests are

    0 ≤ X+tY ≤ m √(1+t²),     0 ≤ Y−tX ≤ r √(1+t²).

An affine lower bound on √(1+t²) is c(t0)+t s(t0) for any midpoint t0.
Round that bound DOWN at the two interval endpoints. Testing the lower
inequalities and this smaller upper support at both endpoints, and the
worst hinge extrema throughout, certifies the retained segment for every
intermediate slope by linearity. Lower chord positions are rounded up and
upper positions down. Reflect to get arm two. A cell passes only after
wall exclusion or a directional gap-floor proof at or below its specified
cap; otherwise it is bisected. Every replay checks a complete binary tree,
no unresolved branch, and verifies the maximum certified leaf bound.
Depth or work exhaustion fails the replay rather than proving anything.

