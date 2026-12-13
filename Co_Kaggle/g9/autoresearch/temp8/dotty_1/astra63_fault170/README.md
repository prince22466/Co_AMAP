# n171 to n170 | internal rational dislocation

**No score offer.** Two different paid dislocations reach **167** at side
13.530529506105397. That is three short of 170 and two below the trivial
13×13 control. A register obstruction proves 167 sharp for the stated
nominal two-chamber architecture at the gate. There is no 169 plus seat.

From Co_Kaggle/g9:

    python -B -m autoresearch.temp8.dotty_1.astra63_fault170.discover
    python -B -m autoresearch.temp8.dotty_1.astra63_fault170.run

The first command reconstructs the three finite stamps by search and
checks the literal coordinates. The second regenerates the count proof,
all coordinates and the v20 receipt. Only S13 n171 is read as geometry;
n170 13.53553390593275 is a scalar comparison, gate 13.53053390593275.
Both commands are single-process. No submission generated.

## Geometry

Coordinates use a lower-left origin. Retain the BL 6×6 (#72–107) and
the NE 8×8 less its southwest corner (#108–170), the latter remounted
at the new outer walls. These are **99**. Write S = width − 8. The NW
chamber is [0,S] × [6,8+S]. Subtract 6 from y locally; reflect the result
through x=y in world coordinates to get the other chamber. The n171
donor pays 20 upright and 16 oblique squares in each chamber. A narrower
170 would require 71 beyond the 99, so **at least one chamber must pay
36** if using these two arms.

Use U=(4x+3y)/5, V=(−3x+4y)/5 locally. In the donor #16 to #19 span
exactly three U pitches with V span .38095238. At the gate even the
whole feasible U width with the 17 outer posts is less than three.
The four-wide straight middle must be broken. For a finite construction,
take the 1/10 mesh in these coordinates (half the .2 support step of
the 3-4-5 lattice). For example the paid 14 stamp is

    (3.5,−.8) (4.5,−.6) (5.5,−.7)
    (3.3, .4) (4.3, .4) (5.3, .7)
    (3.2,1.4) (4.2,1.4) (5.7,1.7)
    (3.7,2.4) (4.7,2.4)
    (3.5,3.4) (4.7,3.4) (5.7,3.0)

The central two-wide ledge shifts **+.5 in U**, giving a split face
where (3.7,2.4) bears across both (3.2,1.4) and (4.2,1.4). The right
column skips one V slot across the break. This is not a rigid movement
of a lobe. The 15 stamp changes the first V from −.8 to −.6 and adds
(3.5,−1.7), but costs the upright #1. The transfer therefore gains no
net square.

To test a physical exit from the arm, use a shallow 5-12-13 hinge. A
3-4-5 square's right tip sits .6 above its bottom, too tall for the
.530527 notch between BL and the NE bank. For h=17/26 put a 5/13-sine
tile at (S−h+e,h), e=(S−5−5/13)·5/12. Its bottom touches BL; at x=S
its upper-right sloping edge passes through the lower corner of the NE
bank. It enters **.0607965064** horizontally. It overlaps all three
old posts by .976046, .246896 and .307692 along their best axes.
Instead repay two axial roles at (3.5,.5) and (S−.5,.5+2h), the hinge
taking the third. Rebuilding the rational interior there pays only 12
in the tested mesh. The hinge is real, not an extra unit.

## Matched registration comparisons

The discovery scan clips each center against walls and every fixed post,
reduces the compatibility graph by open-neighborhood domination, and uses
a small coloring/branch search. Returned stamps for masks 5/7/11 have
919/887/848 raw legal centers, 293/270/261 after reduction, and
401/4370/1114 search nodes. This is a finite design step **before**
the comparison, not a blind speed or predictive-accuracy benchmark.

Use the same 3×6 role slots in all branches:
(3.5+i,−1.8+j), i=0..2, j=0..5. Give each half the same 100 phase
mounts {−.5,−.4,…,.4}², assemble 100 joints. The continuous branch
uses one global phase. Independent lower and upper halves rank their
mounts by their own retained count and join equal ranks (stable order).
The slip branch registers the chosen stamp in its own slots, leaving
all unscheduled slots as in the continuous arm, and uses one common
phase. In each joint omit wall/post violations and branch on both ends
of every overlap until the largest legal returned subset is found.
No unpaired halves count. Even the sum of the independent halves'
maxima ignoring conflicts caps all 10,000 pairings at 13,12,11
rational squares per chamber respectively.

| end roles | continuous | independent | slip | hard slip ledger |
|---|---:|---:|---:|---|
| #0,#2 kept; #1 transferred (5) | 161 | 159 | 167 | 99 + 2(19+15) |
| #0–2 kept (7) | 161 | 159 | 167 | 99 + 2(20+14) |
| hinge + two paid new seats (11) | 159 | 159 | 163 | 99 + 2(19+1+12) |

Each saved winner and the n171 donor calibration passes all walls, every
pair (13,861 per 167), Decimal/Python/pandas default/pandas round-trip
and pinned v20. Nominal C=13.530527. To give strict margins move centers
only by multiplying by 1.0000002 and adding .000001 to each coordinate.
The nominal donor is 13.571428571428584; its similarly padded calibration
is 13.571431085714295. No unit side has been scaled.

## Continuous-center obstruction independent of constructed stamps

This covers the **nominal** chart with the two exterior blocks fixed as
above. Keep per chamber the 17 upright corner posts #3–9,20–29 at
their own wall distances. For masks 0–7 freely keep/drop each original
#0,#1,#2. For masks 8–11 replace those three by the hinge and freely
keep/drop its two paid axial neighbors. A missing post is uncharged
but does not count. All other seats in the NW arm have bearing atan(3/4)
and arbitrary centers; in the SE arm the reflected bearing. The two
masks need not match. These 12² possibilities are not 144 claimed
hard layouts. This bound does not concern free new bearings, moving
the 17 posts, or a different exterior decomposition.

The rational arm pieces cannot leak across the central notch. For a
NW center x≤y, the 6×6 block forces y≥6. The right tip is at
(x+.7,y−.1), so the NE block forces x+.7≤S+1. Hence x−.1<6.
The bottom tip (x−.1,y−.7) forces y≥6.7. Thus the right tip has
height ≥6.6>S+1 and must satisfy x+.7≤S. Reflection gives the
other arm. The special hinge itself is charged separately.

For each post all eight possible signed SAT faces give linear
halfplanes, at least one of which must hold. Per unit normal the
required separation is 6/5 against an upright, 72/65 against the
hinge. For a whole S interval make each signed face independently
easier by taking the lesser threshold at either endpoint (every post
center is affine), and use the larger outside box. Intersect all
pairs of resulting boundary lines, also including each desired strip
boundary. Every feasible SAT branch is a bounded closed polygon,
segment or point, so all attainable linear extrema are bounded by
the extrema on surviving vertices. The script uses integer homogeneous
coordinates scaled by 156,000,000, normal entries ≤12 and |rhs|<200K;
cross products and dot checks fit int64 (<4×10^13). Projected intervals
are rounded out to millionths.

* For widths 13 to **13.542856**, allowed U lies in [2.98,5.98).
  Use the three half-open U columns of unit width, bounding V over
  their closed supersets. In a column any two centers need V separation
  ≥1. Summing 1+floor(V range) and retained roles gives ≤35 per
  arm, or **≤169** overall, without any phase assumption.
* Up to **13.535540** use two ranges split at 13.45 and three narrower
  columns starting 2.978, pitch .9999. The same count is ≤34 except
  when a putative 35 requires saturation in every column. If a column
  with V range [a,b] needs m seats, its zero-based rank j has V in
  [a+j,b−(m−1−j)]. In every saturation case the fourth from the top
  in column 1 lies in [.14,.45] and the second from the bottom in
  column 3 in [−.423,.562]. The same vertex calculation forces
  U_left≥3.3, U_right≤5.2899. The middle column always has an occupied
  rank within strictly one in V of **both**. To verify that, split the
  right rank at V=−.35 and check each case (receipt field 'forced').
  For instance mask 1 in the high interval requires [6,6,5]. The
  selected middle V is in [−.541324,−.351568] below the split, or
  [.458676,.648432] above it. Hence each flank must separate from the
  middle by ≥1 in U, requiring U_right−U_left≥2, whereas at most
  **1.9899** is available.

Therefore the latter bound is 99+2·34=**167**. The physical witnesses
attain that count. This is a scoped negative result, not a lower bound
for general n170. The next design would have to change at least one
of the charged ingredients rather than search another interior phase.


The archived full receipt is `receipt.json.xz`; replay regenerates `receipt.json`.
