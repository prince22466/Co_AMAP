# One exploratory n68 wall-support exchange

Preregistered on the Temp8 board at
5e2de5bbf41b6b2c801cd5b5f7e06f2458ca054e. No pose inputs. Take W=8.779999,
d=1/√2, S=d(x+y−5), T=d(x+W−y−5). The hard fixed 57 in both arms
are 4-step upright banks SW and NW, 3-step SE and NE, and the 25 unit
cells of the rotated [0,5]² block in S,T. Other units and formulas below
are on these coordinates unless noted.

Two routes: conventional (c,s)=(1,0) vs turning the last unit by
(c,s)=(2499,100)/2501. In both, mirror by exchanging S and T. Define

    l=.5−d, R=(W−1)d, C=(1.5W−5.5)d, q=(2W−9)d, m=(W−3)d,
    e=(c+s−1)/2, U=(c,−s), V=(s,c).

The first four arm seats are (l+.5+j,R), j=0..3, at 45° to world x.
Terminal center P=l+4.5+e, Q=q−(.5+s(P−m))/c. It touches the
previous unit on the S axis and the eastern T3 stair tip (m,q)
on V. These 67s must actually be legal with all three parser checks.
Add a world-upright seat centered at (C,C) to get the raw starts.
For distributed starts solve two *physical* terminal contacts:

    U·((C,C)−(P*,Q*))=.5+dc, V·((m,q)−(P*,Q*))=.5.
    X=(c−s)C−.5−dc, Y=sm+cq−.5,
    P*=cX+sY, Q*=−sX+cY.

Displace old seat j by −j(P−P*)/4 on S. Require the exact new U/V
tests and a failed old S test for the treatment cap, no non-neighbor
violations and <.03 worst error in both pressure starts. These are
initialization tests, not accepted layouts.

Exactly two matched pairs: raw vs pressure-distributed seeds in both arms.
All 11 live units independently translate with centers in [.5,W−.5]²
and independent angles, [0,π/2] for the rails and [−π/4,π/4] for the
east cap. No symmetry imposed after initialization. For each endpoint,
at most 240 L-BFGS-B evaluations of the sum of squared positive SAT
and wall violations, then up to 20 signed active-normal minimax LPs
(trust .035 initially, half on rejection, ×1.2 up to .07 on strict
true-max improvement; out-of-trust or failed LP is a rejection).
One last hard fixed-angle LP on the best true maximum, with no free
slack and all current winning axes. Recompute real physical SAT. No
relaxation or optimizer status is a legality certificate. One thread
and ≤45 process CPU s; no extra trial if inconclusive.

For any candidate, expand centers uniformly about box center by 1+3e−8
for transport; require positive true physical clearance >1e−9, walls in
the 8.780 box and all decimal, pandas round-trip, and pandas default
v20 widths ≤8.780 vs n68 S13 8.798795237218288. Sanity controls n67
are not offers. No later search or alternate architecture in this trial.
