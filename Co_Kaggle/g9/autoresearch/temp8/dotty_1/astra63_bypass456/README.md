# n456 | endpoint-strip invariant and weighted bypass

Frozen S13, zero-based square IDs, radians. This is a local impossibility test, not
a fit or a global lower bound. No external coordinates or candidate outputs.

**Scope.** Center source and tested square box at their respective bounding-box
midpoints. Each tested center differs from that source center by at most .05 in
each coordinate, independently. Retain the exact source bearings except the
selected subset of {440,445; 135,149; 434,441; 151,165}, whose bearings are
unrestricted modulo pi/2. All units remain hard and present except in the
explicitly identified deletion-only relaxation.

* With selected units omitted, 46/70 quartets close using these certificates. That
  is not an LP optimum. The 24 not closed by deletion alone are not successes.
* With actual selected units, **all 70/70 quartets** have
  W > 21.846667192843251533328071. Both .001 and .005 gates fail. Each of the 16
  one-from-each quartets fails **both** outer tests. No claim about sub-6e-13 gains.
* Within the eight-register menu any escape needs **both** outer pairs to lose
  both held bearings, and **both** inner pairs to lose at least one: a minimum
  six releases. Four such six-sets escape this test; none is declared feasible.
  Other move families may instead change a fixed arm, depart the .05 chart, etc.

Replay from Co_Kaggle/g9: `python autoresearch/temp8/dotty_1/astra63_bypass456/bypass.py`, or supply
`autoresearch/temp8/dotty_1/astra63_bypass456/trial` as its sole argument to regenerate proof.json.
Requires normal Python assertions and no packages or solver. The JSON interval
endpoints are signed integers in units 10^-24; the final printed hash covers the
whole deterministic JSON. The checker verifies the pinned CSV hash, derives the
bounding-box midpoint by interval arithmetic on the raw rows, and uses outward
integer operations, Machin's identity with alternating remainder, and Taylor
enclosures (cos through degree 24, sin through degree 25) for all constants.
Analytic lemmas used by the checker are given below.

## Common frame and wall arms

Work by contradiction at W <= lambda*T, lambda=.999999999999990,
T=21.84666719284347. Shrink units about their own centers to side lambda,
then divide coordinates by lambda. On the specified held arms inscribe exactly
upright units, and on specified held tilted squares inscribe units at
a=.606238374894957, using lambda*(|cos delta|+|sin delta|)<1 for the raw
bearing discrepancy. A free square keeps **its own** bearing. Thus actual
feasibility implies this common-frame feasibility inside the centered T box.
Work in U=(c,s)=(cos a,sin a) and V=(-s,c). Set h=(c+s)/2. Two of the
configurations are half-turned for identical notation; no label is moved by
this change of coordinates.

In each `spec` entry the four explicit chains run in from left, bottom, right
and top. Consecutive upright centers stay ordered with transverse difference
strictly below 1 over the whole chart, forcing at least 1 longitudinal distance.
At the left stop L the upper-right corner is therefore componentwise at least
the virtual corner C=(length_x-T/2,length_y-T/2); at the right stop R the
lower-left corner is at most D=(T/2-length_x,T/2-length_y), using the
appropriate arm lengths. In all four cases

    U·(D-C) = (T-20)c + (T-21)s < 2.

A fixed tilted square next to L needs U clearance at least .5 from C.
Indeed, its two coordinate differences from L are positive, both x and y
separations fail even against the more permissive virtual corner, and its V
difference from the actual stop is too small to separate. Only +U remains.
This is checked for each such pairing, reflecting both coordinates for R.

## Outer invariant: one free unit cannot shorten the strip

Use L -> A -> B -> R with A at **any** bearing beta in [0,pi/2), B fixed at a.
Call u,v the U,V coordinates of A-C; b,w those of B-C; g=b-u, z=w-v.
The checker certifies, for each direction of each outer pair,

    -.404 < v < 0,   w > -.318,   |z| < .226,   .86 < g < 1.14.

We show b >= 1.5. The fixed stop at the far end gives U·(D-B) >= .5, a
contradiction. Thus either choice of the one free member fails separately.

Let t be the absolute bearing discrepancy folded to [0,pi/4]. Let
H(t)=(cos t+sin t)/2. In SAT for A,B, B's V cannot separate; A's axis
perpendicular to its nearest U axis cannot either: its projection magnitude
is at most 1.14 sin t + .226 cos t <= 1.366/sqrt(2) < 1. Thus the remaining
possibilities are g >= .5+H(t), or

    g cos t + epsilon z sin t >= .5+H(t),

where epsilon is the sign of the nearest-axis difference. Both imply g>=1;
more precisely

    g-1 >= min(H(t)-.5, .5(sec t-1)+.274 tan t).

Now consider the actual L,A stop. The center differences are positive in x
and y. A mixed-sign separating normal implies separation along its positive
coordinate, because the required SAT distance .5+H(beta) is the same on all
four candidate axes. The y alternative fails since (A-C)_y<.25. For the
positive face at beta, by componentwise domination of C,

    u cos(beta-a) + v sin(beta-a) >= .5.

If beta>=a this gives u>=.5. Otherwise t=a-beta and u>=.5 sec t+v tan t.
If A also furnishes the A,B separating face then the two inequalities add to
b>=.5+sec t+(.5+w)tan t >=1.5. If B furnishes that face then b>=1.5 since

    [H(t)-.5+.5(sec t-1)] / tan t
       = (cos t + (1-cos t)^2/sin t)/2 >= cos(a)/2 > .404.

The limiting case t=0 is immediate.

Finally the x alternative gives u >= (H(beta)+s v)/c. For t>=a the lower
bound on g-1 above exceeds .195; using H(beta)>=.5 gives b>1.52. For t<=a,
H(beta)>=H(a-t) (the other choice differs by (c-s)sin t); concavity gives
H(beta)>=.695-.324t and H(t)-.5>=.32t. Also tan t>=t, sec t>=1+t²/2
(by the second derivative). Hence, writing b0=(.695-.404*.570)/.822 and
k=.324/.822,

    b-1 >= b0-k*t + min(.32t,.274t+.25t²)
        >= b0 - max((k-.32)a, (k-.274)^2) > .52.

This finishes all faces and all angles analytically; there is no angle
subdivision, active-face guess or solver-status inference.

## Inner invariant: the alternate side is also blocked

For the fixed inner pair i,j the end stops already charge .5 each. A +U
separator between them would add 1. The only other possible separator by
sign is -V, requiring V·(i-j)>=1. The two configurations (second half-turned)
have the following independent secondary arms:

    i      j      upright k -> b -> e -> q -> j
    434    441    439 -> 444 -> 451 -> 445 -> 441
    165    151    406 -> 386 -> 134 -> 149 -> 151

The second left-wall arm plus bottom wall gives virtual corner C0 under b.
The k,b stop charges .5 on U and b,e charge another 1 by the same forced-face
guards. The right wall bounds e_x<=T/2-h. Therefore

    V·e >= [c(U·C0+1.5) - (T/2-h)]/s.

Each step e→q and q→j has positive V difference and absolute U difference
below .392. Even when q is free its inscribed radius-.5 disk must clear the
other unit's fixed V face; hence the V difference is at least 1 on each.
Combining with the chart's upper V·i bounds V·(i-j) by .992734676 and
.996759363 respectively (rounded upward). Neither switch is possible.
No coupling assumption on q's angle, or on any selected center, was used.

## Independent deletion-only signed check

An additional frozen 64-row nonnegative integer combination blocks the
434,441 switch even after omitting **all six other special roles**, including
445. This is why the first inner test can certify deletion instead of merely
rejecting a hard free-bearing patch. It uses the original, not normalized,
coordinates and bearings. For each fixed pair put d=p_j-p_i, center changes
x_i,x_j, and R=.5+H(a_i-a_j). A feasible signed SAT normal m obeys

    m·(x_i-x_j) <= m·d-R.

Discard a normal only if m·d-R+2r||m||_1<0 (r=.05). For a common reference
normal n every remaining alternative gives

    n·(x_i-x_j) <= max_m { m·d-R + 2r||m-n||_1 }.

For 434,441 only, condition on the switched branch; the checker includes
also the normalized -V branch directly at original scale with RHS offset
lambda, so this covers the inscribed-square switch without assuming the raw
axis was exactly V. No other pair is branched. A wall row for coordinate k
with sign s0 has left side s0*x_ik + (S-W)/2 and right side
S/2-H(a_i)-s0*p_ik, S=21.846667192844. Multiply by the frozen nonnegative
weights in the code and pay r times the full L1 norm of the **uncancelled**
center coefficients. The resulting signed inequality implies, for the
switched branch alone, W>=21.84802996001422967. A floating LP suggested
the weights, but the replay uses only rational interval arithmetic.

Coverage enumeration: either outer pair untouched accounts for 29 quartets.
The independent 434/441 deletion check adds 13. Holding 151/165 and their
secondary role 149 adds four. These 46 certificates use no selected unit.
The disk and strip lemmas above close the other 24 when all units must exist.

