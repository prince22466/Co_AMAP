# n260: the two opposite small leans cannot both be paid for locally

This is a **conditional bound**, not a packing result. Only the unchanged S13
n260 is a witness. All four v20 readers accept it, side
16.6335209398399339. No fitting and no external poses. The ceiling is 98 of
the 99 named support roles jointly at material width 16.628520939839933, not
an unrestricted square-packing bound or a claim that 98 is attained. The
other 161 roles played no part. All label numbers are zero-based square_id.

Replay from Co_Kaggle/g9:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    D=autoresearch/temp8/dotty_1/astra63_bank260
    python -m autoresearch.temp8.dotty_1.astra63_bank260.bank "$D/trial"
    python -m autoresearch.temp8.dotty_1.astra63_bank260.audit "$D/trial"

Each recomputes and compares its JSON byte for byte; --write generates the
files. bank.py uses no solver. Arithmetic for every proof bound including
trig enclosures is integer outward-rounded at K=10^14. audit.py separately
checks all source bearings, the raw tip relief, and the unchanged source
through the four v20 parser routes. The two receipts explicitly distinguish
an exclusion from an attained width.

## What was measured

#146 (clockwise 7.37479°), sitting over the corner of #147, passes the
lowest vertex of #32 at (8.43579810, 4.95193592). A flat seat over that
corner cannot pass it below 5. This 0.04806408 vertical gain is real, not a
histogram feature. In fact **with #146 neutralized, even the right arm alone
requires width >16.66380** in the stated neighborhood (allowing all the
other seat motions). That is >.03027 wider than the actual S13 arrangement.

At material width the right arm instead needs clockwise b > .137 rad
(7.84952°) for #146. The more it tips the more horizontal room it consumes
upstream of #153. Then the opposite arm requires counterclockwise d < .036
rad (2.06265°) for #47, rather than its present 7.2544°. That *appears* to
open the elbow. But it puts #46 at x >= 4.69003079 (move > .03232), and
charging its bearing and position against #127 closes the last exit.
Allowing #46 to travel .149 in x does not cure it.

## Scope of the test

Work in [0,W]^2. Compare centers with the raw S13 x,y, with at most .021
change per coordinate for each of the 99 labels in trial/proof.json.
Exceptions: #47 may change x by .030, y by .066; #46 x by .149, y by .030.
Angles are signed modulo pi/2. The JSON gives all nominal bearings/intervals
as integers in units 1/K; flat means zero. Independent intervals in radians:

* #146: -b, 0 <= b <= .20; #47: d, 0 <= d <= .16; #46: e in [.305,.33].
* #53/#87/#108 in [-.025,-.016] independently; #101 in [-.020,-.012];
  #153 in [-.095,-.086]; #92/#93/#94/#102 may cross zero in [-.02,.02];
  #121 in [-.10,.10]. #145 is entirely absent.
* The remaining named roles retain their nominal S13 angles rounded to
  1e-9 rad. Independent offsets up to 1e-7 rad from the nominal values
  are allowed. For this allowance inscribe in every unit a square of
  side 1/(1+1e-7) at the nominal angle, since cos(t)+abs(sin(t)) <= 1+abs(t).
  Rescale the coordinates and width by 1+1e-7. The code uses slightly
  enlarged center boxes and W=16.628523, and 16.663805 for the neutral
  bound. It suffices to treat the interval-valued roles at their actual
  angles without changing them. For the reported necessary b and d the
  interval-valued roles are taken literally.

No touching edges, equality of centers, or chosen SAT faces are presumed.
Every named role must be present. Leaving these boxes, changing the core
bearings, reversing handedness, or using another seat network is not
excluded. This does not claim that just moving #127 farther suffices.

## Proof map

Write h(t)=(cos(t)+abs(sin(t)))/2, q(t)=(cos(t)-abs(sin(t)))/2,
u_t=(cos(t),sin(t)), v_t=(-sin(t),cos(t)). U,V are projections onto
u_a,v_a with a=.427661253 and c,s=cos(a),sin(a). When a pair of squares
with angles i,j are disjoint, at least one signed axis from either square
has center gap >= .5+h(i-j). sat_check rejects all unlisted alternatives
by interval projection of the entire motion boxes, not by inspecting only
the original contacts. spread_path uses the smaller required projection
over both possible owners of a face at each step. For example, on a
positive U step, with transverse component r in V and separating face
u_i, the required U difference is >= (.5+h(i-j)-r sin(i-a))/cos(i-a).
stack uses overlapping transverse intervals of uprights, so the ordered
centers cost at least one each. line checks full chords: horizontal offset
from a vertical cut (or vertical offset from a horizontal cut) < q(t)
gives chord sec(t). Chord order follows from the listed center gaps and
small transverse shifts: the central chord midpoint moves longitudinally
by at most |tan(t)| q(t) < .11 in these probes. Use a one-sided limit at
a vertex or a shared wall.

### 1. Right arm: a payable drop, not a free angle

#147 is forced to x>=7.5 and y>=3.5 by the eight-wide and four-high
upright stacks. The separating normal from #147 to #146 is v_(-b) or
vertical. Either gives (sin b,cos b) dot (p146-(8,4)) >= .5: in the
vertical case y146>=4+h(b), x146>=8 and cos(b) h(b)>=.5. To reach #32
from #146 the required face is v_(-b), so the lower vertex of #32 must
satisfy

    (x32-q(a)-8) sin b + (y32-h(a)-4) cos b >= 1.             (R)

To upper bound its left hand side one must simultaneously pay for the
two columns and the transverse step between their lower ends. The #52
stack gives x52>=5.5, y52<=W-3.5. The #127→52 face is v_a or vertical;
even in the latter case x127>=5.5+(.5+h(a))(1-c)/s from its box, giving
the same bound on V127. A cut above #50 through #89,#170,#248 gives
y50<=W-3-h(a). The other two cuts have **additional** costs:

* At y53-.43 the #52 stack ends no earlier than 6. At the higher line
  through #50's left tip, #53 has advanced its right face by another
  tan(|theta53|) times the height difference, on top of sec(theta53).
  #121 then costs at least one. Hence x50>=8+h(a)+X, X>=.0076724162.
* The mirrored cut at y101+.43 from #154/#100/#244 and then the right
  tip of #37 gives x37<=W-4-h(P)-Y, Y>=.0055893259, P=.431446990.

The seven-step #32→127 column, eight-step #37→50 column and three-step
#32→35→136→37 crossing are checked explicitly. Therefore

    V32 <= c(W-3.5)-5.5s-.5-h(a)-7
    V37 <= c(W-3-h(a))-s(8+h(a)+X)-8-E
    U32 <= (W-4-h(P)-Y+s V37)/c-3-D

where E>=.0010179801, D>=.0034134802. Both U32 and V32 enter (R) with
positive coefficients. The exact right-arm envelope misses by >.05137
for b=0 at the gate. Its b=0 left side grows with W at slope
s(1+sc)/c+c^2, so it still misses at 16.663805. This extrapolation uses
only the right stacks and angular boxes, not any west-only tests that
depend on the gate. Across all 1,370 bins b<=.137 the residual deficit
is at least .00022568.

### 2. Carrying the larger lean back to #143

Set b>.137. The right corner of #146 at y146+q(b) has to leave a full
eight chords (#153,92,93,94,102,175,174,254), the first >=1.0037, if
y146-y153<=.02001. Then

    x146 <= X = W-8-h(b)-.0037
    y146 >= Y = 4+(.5 + (8-X)sin b)/cos b.

The displacement condition is **not** required. In the other case cut
through the right corner of #153 instead, leaving the last seven. Put
g=-theta153. The u_(-g) face dominates u_(-b) for #146→153 in these
boxes. With r=y146-y153>.02001, this gives

    x146 <= W-7-h(g)-(.5+h(b-g)-r sin g)/cos g.

We need only x146-y146 tan b. Here r costs tan b but saves just tan g,
so r=.02001 is most favorable. The derivative in g of h(g)+.5 sec g
-(q(b)+.02001)tan g is positive (verified), so use g=.086 and the
smallest allowed y153. Even this gives <=X-Y tan b in all 630 b bins.

The four-unit bottom chord below #143 gives y143>=4+h(a). Its required
u_(-b) separation from #146 then bounds x143 by
X+(y143-Y)tan b-(.5+h(a+b))/cos b. The other end of the parallel path
#143→#27→#47 requires V143<=V47-7-.5-h(a-d). For the #27→47 step even
a v_d separator implies this v_a inequality: x27-x47 exceeds
(.5+h(a-d))(cos d-c)/sin(a-d) throughout. The necessary lower bound on
x143 grows at slope c/s > tan b in y143. Evaluate both at 4+h(a).
The upper bound there is 6.88296107 or less.

### 3. The other hand: #47 cannot simply flatten in place

Write A=.468191975, B=.428524332, m=cos B, n=sin B.
#219 is at least (.5,8.5); #51 has x>=2.5,y<=W-4.5. #219→9→15→22
implies u_A dot p22 >= cos A+9 sin A+2+h(A-B). On the last step
u_A gives at least the u_B projection, even if u_B supplies separation.
#22→51 requires v_B dot p22 <= m(W-4.5)-2.5n-.5-h(B). Rotate the two
bounds to get a lower bound on u_B dot p22. Thus u_B dot p47 >= Umin,
that bound plus .5+h(B-d) (#22→47 has no easier face).

The top of #47 could actually run outside the #57 column. The vertical
probe through min(x47+q(d),4), using #57,#84,#105,#246, therefore gives
only y47<=Y0+tan d max(0,x47+q(d)-4), Y0=W-4-h(d).
Set X0=(Umin-nY0)/m, also raising it to 3+h(d) for d>=.09 using #51.
Set eta=tan d max(0,X0+q(d)-4). For x47<=X0 use y47<=Y0+eta and
x47>=X0-eta n/m. For x47>=X0 the maximum possible V47 can only decrease
as x47 grows, since tan d<s/c. Thus those same two bounds substituted
at equality upper bound V47 in either case. For all d>=.036 the
necessary x143 at y143=4+h(a) is >=6.88334531, missing by >.00038425.

### 4. The small-d escape must pay for #46 and #127 together

For d<.036, only Umin was used in X0. The above substituted pair also
lower bounds x47+y47 tan d, since tan d<n/m. #47→46 then requires

    x46 >= X0-eta n/m + (Y0+eta-y46)tan d + (.5+h(e-d))/cos d.

Even allowing y46 up to 12.036 gives x46>=4.69003079. Now link #46→127
via u_e, adding (.5+h(a-e))/cos e + (y46-y127)tan e to that RHS.
Since tan e>tan d it suffices to take y46=11.975 as the lower bound in
*both* terms. The first h(e-d) term increases at rate >=.30 in e. This
is the link used by close(), not two independently chosen poses.

#127→53→87→108→245 reaches the upper wall. For a #127→53 v53 separation,
the first and last rises follow directly from the possible small signed
tilt faces. For the two intervening rises use >=1-sin(.025)|dx|.
Then y127<=11.98542194, forcing x127>=5.79747655 versus <=5.79505032.
If y127 is higher the only remaining face to #53 is u_a; it implies
x127<=5.78136897, while the link using the full y127 box still needs
x127>=5.79223931. No #46 placement covers both requirements.

