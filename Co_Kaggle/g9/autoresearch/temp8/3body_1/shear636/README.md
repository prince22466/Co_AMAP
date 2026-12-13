# The two-axis shear cannot release the 636-square control at W=437/17

**A full 636 fits at W₀=13+18/√2.** At 25+12/17 the single continuous
family below cannot fit all 636. Unlike the earlier annulus637 check,
all 324 inner units are re-registered. Their offsets and common angle
are still constrained. This is not a bound for unrestricted placement,
independent angles, different phase rules or moved banks.

The S13 scalar at 636 is 25.727922061357983; W₀ ties it to roundoff.
At 437/17 the conditional direct saving would have been .00087393.
No incumbent layout, search, fit, exported poses or score result.

## Geometry and control

Center the world box at the origin. Put d=1/√2, u=d(x+y), v=d(x−y),
B=Wd. The host becomes |u|+|v|≤B. At each corner hold T12: upright
unit cells at integer inward lower-left offsets i,j≥0, i+j<12,
78 per corner. The +u bank is the union, clipped to the host, of

    u ≥ A + |v−t|,    A=B−13d,    t=±d, ±3d, …, ±11d.

Indeed it is the union of the rectangles from the common corner to
the twelve exposed tips (A,t). Rotate for the other three banks.
At W₀, A=9, so the 18×18 unit grid on [−9,9]² in these coordinates
clears them; its corners clear the walls too. The exact replay checks
all 201,930 pairs and 2,544 wall inequalities.

## Proposed registration at W=437/17

Set A=(216/17)d. For i,j∈{−8.5,−7.5,…,8.5}, and ANY odd
nonincreasing function f on these labels, put one unit at

    Rα (i−f(j), j+f(i)),

with its axes rotated by the same Rα in the u,v frame. Here Rα is
counterclockwise and 0≤α≤π/4. The mirror image of the whole chart
has the same verdict. These units do not overlap one another: for
positive Δi and nonnegative Δj, their first local component increases
by ≥1; for positive Δi and negative Δj the second decreases by ≥1.
Equal i is immediate. The issue is contact with the four fixed banks.

Let c=cos α, s=sin α. At c=s all units are upright in world axes,
so a generic unit-spaced marker grid with phase in (12/17,1) in
each coordinate from the lower wall gives at most 25²=625. Each
upright contains exactly one marker in its interior for generic phases.
Assume henceforth c>s.

Write F=−f(8.5)≥0 and r=As−F. Each added unit must be within
|u|,|v|≤A+d: if |v|≤12d the nearest tip index is within d; outside
that interval the external wall gives |u|≤B−12d=A+d. Swap axes for v.
Every center thus has coordinate magnitudes at most A+d−.5. At i=j=8.5
the squared center radius is 2(8.5²+F²), so F<4. In particular
−4<r≤As≤108/17.

## Tip rule, including bin boundaries

Consider the i=8.5 column. In pre-rotation coordinates a tip (A,t)
is at (Ac+st,ct−As). It lies in the transverse span of row j when

    |ct−r−j| ≤ .5.

Then necessarily **f(j) ≥ 9−Ac−st**. Otherwise the point on that
unit's right face at the given transverse coordinate is strictly
ahead of the tip along (c,s). The ray stays strictly in the bank
wedge because c>s. A point outside the host fails the wall check;
even a point exactly on a host wall but strictly inside the wedge
forces an open overlap by nearby interior points of the unit.
This argument includes face endpoints, so either bin at a tie is
subject to the inequality. The union of the row bins is [−9,9].

For both central t=±d, |ct−r|<9. If r≤0 then cd−r≥−(−cd−r),
so choose labels j₊≥−j₋, e.g. choose the larger available label
at each tie. Oddness and monotonicity give f(j₊)+f(j₋)≤0, contrary
to the tip-rule sum ≥2(9−Ac)>0. Hence r>0.

Take the largest positive t in the menu with ct+r≤9. Such t exists
since d qualifies. The negative tip −t then has a bin, and f(j)≤F
gives

    r ≤ A(c+s)−9−st.

If t≤9d, the next offset t+2d fails even with a closed bin, so

    18 < A(c+s)+(c−s)t+2cd
       ≤ c(A+11d)+s(A−9d)
       ≤ sqrt((A+11d)²+(A−9d)²) < 17.

Thus t=11d. Consequently

    r ≤ sqrt(A²+(A−11d)²)−9 < .07.

Since .5≤cd≤d, the central bin arguments ±cd−r now lie strictly
in (0,1) and (−1,0) respectively. The forced labels +.5 and −.5
have f values summing to zero, again contradicting the positive
tip-rule sum. No angle or offset was sampled.

Replay: `sha256sum -c checksums.txt && python3 -B check.py | cmp - receipt.json`.
Uses only exact integer and rational arithmetic in the basis 1,d.
