# Crossed rails: a pivot change buys one place, nine still missing

**The matched count changes from 47 to 48 at side 7.960.** The two bars
turn a nominal eight-unit row and column into exact opposing wall contacts.
Changing one shared-seat index redistributes the four residual chambers.
The maximum is 48 over all six registrations below **with upright fillers**.
Consequently any 57 here retaining this exact rotor needs at least nine
nonuprights in addition to the rotor. This does not exclude other 57s:
it is not a bound for broken bars, another bearing, a changed host width,
or general packing. No candidate, production pose read, fit or score.

## Exact mechanism

Put c=24/25, s=7/25, H=(8c+s)/2=3.98. In [−H,H]² take two solid
8×1 rails of eight abutting unit squares along u=(c,s) and v=(−s,c).
One seat is shared. Let the bar centers be (0,B) and (A,0) respectively:
these zero coordinates are forced by the exact horizontal and vertical
wall spans. The common unit is at rail offsets −p/2 along u and −q/2
along v for odd p,q in [−7,7]. Equating centers gives

    A=−(cp+sq)/2,  B=(sp−cq)/2.

The other wall bounds are |A|,|B|≤H−(4s+c/2)=2.38. Exactly 24 of
64 signed choices pass, in six orbits under (p,q)→(−q,p) (rigid quarter
turn). The rail tiles lie on the perpendicular integer axes through the
common tile, so there is no second overlap. The replay independently
checks all 105 rail pairs and four wall extrema for each orbit.

| p,q | NE | SE | SW | NW | 15 + fillers |
|---|---:|---:|---:|---:|---:|
| 1,1 | 11 | 9 | 6 | 7 | 48 |
| 1,3 | 15 | 7 | 3 | 8 | 48 |
| 1,5 | 20 | 4 | 0 | 9 | 48 |
| 3,1 | 13 | 12 | 4 | 3 | 47 |
| 3,3 | 18 | 10 | 2 | 3 | 48 |
| 3,5 | 24 | 6 | 0 | 3 | 48 |

In particular (3,1)→(3,3) changes one pivot by one tile. Five new NE
seats cost two SE and two SW seats. Both arrangements use the same
size, bearings, rail counts, and full freedom to place every upright;
these are endpoints, not a claim of a collision-free motion between them.

## Why the upright counts are exact

Each solid bar spans the box in one coordinate. An upright's connected
open interior must be wholly above or below the first bar, and wholly
right or left of the second, since no point of that interior can be in
a bar (even a bar seam is a limit of tile interiors). Equivalently compare
with the continuous midpoints of the bar sections at each x or y.
Hence every upright belongs to one chamber. Rotate a chamber to NE.

At x the first bar's top is
B + min((.5+s x)/c, (4−c x)/s). It increases up to H−s, then decreases.
At y the second bar's right edge is
A + min((.5−s y)/c, (4+c y)/s). It increases up to −H+s, then decreases.
Each reaches its relative peak 4s+c/2=1.60. For an upright of bottom
height w and center abscissa x, the latter edge's maximum over [w,w+1]
is attained at max(w,−H+s), since w+1≥−H+1>−H+s. The former top's
maximum over [x−.5,x+.5] is attained at min(x+.5,H−s), by symmetry.
These comparisons require axis-aligned unit fillers, not just their
incircles or centers.

Thus raising an upright at fixed x helps clear the first bar and cannot
harm clearance to the right of the second. Round each NE upright center y
up to H−.5−floor(H−.5−y), leaving x unchanged. This stays below the
ceiling. Every previous vertical separation ≥1 remains ≥1 because
floor(z+1)=floor(z)+1; horizontal separations are unchanged. Hence no
loss from this simultaneous rounding. This is a per-chamber upper-bound
argument; simultaneous attainability is checked separately below.

The seven possible bottom levels are w=H−1−j for j=0,…,6. The allowed
center x values in that row form the closed interval

    lo = max(−H+.5, A+(.5−s max(w,−H+s))/c+.5),
    hi = H−.5                                      if w≥B+1.60,
         min(H−.5, (c(w−B)−.5)/s−.5)             otherwise.

Count max(0,1+floor(hi−lo)) on each row. Place the centers at lo plus
successive integers, rotate back, and combine all four chambers with
the 15 distinct rail units. Exact separating-axis tests on each entire
construction, including between chambers, attain every row count.

## Verification and relevance

Run `python3 -B check.py | cmp - receipt.json` with standard Python.
Receipt triples are number of inequalities or pairs, zero margins and
minimum signed gap. Touching is allowed; the synthetic arithmetic is not
a guarded competition file. The six cases check 6,721 distinct within-case
pairs and 1,148 wall inequalities. No pose files are required or generated.

S13's n57 scalar is 8. Only a **hypothetical** complete 57 at this width
would save .00529–.00530 directly after multiplying by 1+10^-7. The
previous scalar-only diagonal envelope (559 old modules) would price
that hypothetical root at .0177962457 in total across unique counts
56,57,72,240,241,272,553. To reproduce using diagonal_price/check.py,
form B as in its main() and evaluate
gain(lookup(B),incremental(B,[module(57,796*T//100)])[2],True).
Neither number applies to 48, which is worse than a side-7 grid.
