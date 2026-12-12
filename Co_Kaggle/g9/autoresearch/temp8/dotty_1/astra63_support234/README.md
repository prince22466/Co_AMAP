# n234: four disjoint blades and a coupled corner ablation

At W <= 15.799554977481999, changing a single seat is insufficient in
either of two local motion charts:

* **Small shifts.** Four genuinely label-disjoint obstructions, 16 roles
  each, require at least four exceptions among 64 designated roles.
  All four interiors of each six-square blade may turn arbitrarily.
  Each retained center may move by .0061 Euclidean.
* **Larger shifts.** With .014 Euclidean center motions, 83 overlapping
  obstructions on 143 roles require **at least three** exceptions. The
  first 82 leave just three possible two-role cuts, all involving #219.
  Removing #219 exposes a two-way separator choice; both ways fail.
  The two broad families are not vertex-disjoint, and the number 83
  does not count independent improvements.

An exception is an absent role, or one moved or rotated outside its
specified chart. These statements allow deleting an exception entirely.
They bound how many registered roles can coexist, **not** unrestricted
n234 capacity. Hitting the selected obstructions need not give a feasible
packing. There is no new pose or score offer.

## Reproduction and domain

From Co_Kaggle/g9, with the local common evaluator and pandas:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD
    D=autoresearch/temp8/dotty_1/astra63_support234
    python "$D/support.py" "$D/trial"
    python "$D/audit.py" "$D/trial"

Both compare JSON receipts byte-for-byte; append --write to regenerate.
The proof is standard-library only. It uses exact input rationals and
outward integer intervals with denominator K=10^18, padding sine and
cosine Taylor expansions through degrees 19 and 18 by 1/K on [-1,1].
A suffix K or K2 means units of 1/K or 1/K². Neither proof uses LP
status. The unchanged n234 source passed decimal, float repr, pandas
default and pandas round_trip through the local v20 evaluator; its
width is 15.8045549774819990000000368... . No other donors were used.

Use the lower-left box [0,W]² and the zero-based square_id references
from S13 shifted by (+7.9022808220337,+7.9022808220337). The lower
tilted group, including #203, nominally has bearing -a with
a=.4637008909122724 rad. The upper tilted roles use their individual
S13 bearings, including #204. Wall strings are upright. In total the
largest nominal-to-source error among the 143 labels is <=9.40e-16 rad.
All other labels are ignored. The small chart does not constrain the
four interior bearings of any blade. No common translation is required;
each retained center may move independently within its radius.

To include independent bearing uncertainty, inscribe a square of
prescribed bearing and side 1/(1+e) in each actual square whose angle
differs by <=e (cos e+|sin e|<=1+e); inscribe at the unchanged bearing
if unrestricted. Dilate about (0,0) by 1+e. At the requested gate the
following two expanded checks imply the same exception counts:

    shifts <= .0060, independent e=.000001  -> r=.0061, W<=15.799571
    shifts <= .0137, independent e=.000010  -> r=.0140, W<=15.799720

The extra center drift is <=sqrt(2) W e. The unperturbed bounds below
use W=15.799555, rounding the requested side *up*.

## A. Four independent obstructions

Take c=cos a, s=sin a, U=(c,-s), V=(s,c), h=(c+s)/2. Each blade
starts at i, ends at j=i+5, and is extended to the two y walls as
follows (the ranges are inclusive).

    i..j    bottom support    top upright string
    8..13   wall              183..191,225
    14..19  wall              165..173,224
    30..35  138               148..155,222
    36..41  120               130..137,220

The wall strings have ten upright roles apiece, counting both sides.
Every link is checked against all signed SAT faces that could separate
after 2r relative motion. In particular the alternatives #13→183 and
#120→36 are tested with the true y bound from the wall string or
bottom wall, not just their original active faces. The result is

    y_j - y_i <= D = W - 10 - 2h.

In the V direction a line through the nominal first center passes
within .2071 of the six centers, even after motion. At such an offset
a unit square of any bearing has chord length >=1: for a folded angle
t in [0,π/4] the length is sec t in the center band, and otherwise
((cos t+sin t)/2-|offset|)/(sin t cos t). Its threshold for length
one is at least 1/sqrt(2)-.5. Chords contain their projected centers
and are strictly ordered along the line. Endpoint chords are centered
about their projections. Nonoverlap thus implies V·(p_j-p_i)>=5.

Consequently x_j-x_i must increase by at least

    g = (5-cD)/s - (x_j_ref - x_i_ref) > .00999862.

The upper endpoint also has to move down by b>.00499997. If the
bottom moves left by the full radius r=.0061, the upper endpoint
still needs squared displacement >=(g-r)²+b² > r² by more than
.000002989. This contradiction holds separately on each 16-label set.
In particular, at this scale their wall columns do not share even
one seat.

## B. The larger chart: 78 lower routes

Retain the same chord requirement, now with r=.014. It gives

    U·(p_j-p_i) >= (5c-D)/s = d.

All links listed in FORWARD in support.py are independently guarded:
their only possible separation in the listed order is along U and
costs >=1. They give 1,3,10,25 alternative routes from #13,#19,#35,#41
respectively to #203. The #203→226 link uses U, and either bottom
stack #192→205→226 or #212→205→226 forces y226>=2.5. Thus

    U·p203 <= (W-.5)c - 2.5s - .5 - h = M,
    U·p_i <= M - number_of_route_links - d.

This upper bound is below U·p_i_ref-r by >.00165109 in all 78
certificates. Each certificate uses only one of the two bottom stacks.
This is the coupling effect of #203/#205/#226: it amplifies the shear
above, even when doubling the independent displacement budget.

## C. Four upper routes, including alternatives

The upper angles are not flattened. For an ordered displacement q
and a unit direction E, set F perpendicular to E. A separating face
normal n from either square requires n·q>=m, where
m=.5+(cos(delta)+|sin(delta)|)/2 at these bearing differences.
The code rejects only normals with n·q_ref+2r<m. On every remaining
one, n·E is positive along the chosen path and

    E·q >= [m - (n·F) (F·q_ref + [-2r,2r])] / (n·E).

Taking the minimum lower endpoint across all surviving normals gives
a valid step bound without choosing a face. run() sums these; even
incompatible successive choices are allowed in the relaxation.

Three six-square rows run from i to i+5, beginning at #73,#79,#85.
Use the first bearing's axes E=(C,-S), F=(S,C). A guarded 13-seat
top row puts #218 at x<=W-12.5,y<=W-.5. Each rise below therefore
gives an upper bound on F·p_i. Since x_i is at least its half-extent,
this forces a lower bound on E·p_i and then on E·p_(i+5). Each
right seat has a ten-square upright string to the right wall:

    rise                         end pair    excluded faces / shortfalls
    73→80→87→92→204→218          78→122      x >.004367, tilt >.001331
    79→86→92→204→218             84→124      x >.001535
    85→91→204→218                90→125      x >.001639

The fourth route does not need #204. #102 and the #109..112 stack
force (x112,y112)>=(1.5,3.5). In #78's frame, a lower V projection
bound runs along #112→58→59→60→67→72→78. For the other projection,
use x73 at least its support and V·p73<=V·p73_ref+r, then #73..78.
Seat #123 has x<=W-9.5 via a rightward string, y<=W-6.5 via
#123..128→219. For #78→123 the tilted normal falls short by >.006281
and the x alternative by >.001199. The other signed axes were already
excluded. These bounds use simultaneous x/y support, not three
independent aperture estimates.

## D. Removing #219 does not turn off both loads

Exhausting all pairs of the 143 support labels leaves just
{203,219}, {205,219}, {226,219} as possible hits of the first 82
obstructions. The final certificate uses none of those four labels.

Without #219, consider #214→128. The only possible directions are
-y and +x. In the first branch, #214 replaces #219 as the ceiling
of #123..128: the fourth route above still fails. Switching to +x
instead requires x128-x214>=1, a horizontal slip of >=.01555222526
from the source. It also forces

    x218 <= x214-2 <= x128-3 <= x128_ref+r-3

by #218→211→214. Recompute the #79 rise with this relaxed x218 cap,
without the former long top row. The #84→124 x-face is still short
by >.000837, or >.000605 at the expanded width. Thus the putative
switch reintroduces the other obstruction.

There is no pair hitting all 83 role sets. The triple #203,#204,#123
does hit all of them, making three the exact minimum for this finite
certificate family only. It is not a suggestion that removing or
rotating those three is sufficient for a legal packing.
