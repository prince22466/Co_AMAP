# Two angled seams: a legal 454 and a ceiling of 460 with 398 fixed

At **W = 31/√2**, keeping the two T10 banks and twelve full rows
specified below permits at most 460 units. All other units may have
arbitrary centers and independent bearings anywhere in the box. **460
is not an attainment.** The result does not cover changing any of the
398 fixed units, other widths, or general n462. Unlike bevel463’s
rational tilted-row endpoint extension, this tests the interface between
fixed 45° rows and fixed upright corner stairs.

S13 scalar widths are 21.793975876594065 at 454 and 21.947886691727408
at 462. The 454 here is wider. A 462 here would save about .00128
directly; it was not achieved. No pose input, optimizer or submission.

## The exact control and released region

Let d=1/√2, u=d(x+y), v=d(x−y). The host is |v|≤min(u,31−u).
In its lower half put T11: upright cells at integer lower-left
coordinates (i,j) with i,j≥0, i+j<11. Add seven rows of rotated
squares parallel to u,v: at u=k for k=9,…,15 place centers at every
integer v from 1−k to k−1. Reflect everything by (u,v)→(31−u,−v).
T11 has u≤12d<8.5; row endpoints meet the sloped walls. Each half
contains 66+17+19+21+23+25+27+29=227. The exact replay checks all
102,831 pairs and 1,816 wall inequalities, including both ends.

Release i+j=10 and the row at k=9 in each half. Keep the 55 T10
units and the six rows k=10,…,15 per half. Exactly 144 units are in
those six rows. Returning 32 per side instead of 28 would give 462.

## Why the transverse end wings do not offer a bypass

In a lower retained slab a<u<a+1, a=k−1/2, the entire interval
|v|≤a is occupied by a gapless row. Either open wing has width u−a<1.
A new square centered there would have a chord parallel to v through
its center of length at least 1, impossible. At any horizontal row
interface this argument uses the limiting chord from the retained
side: an interior segment in the blocked interval would overlap a
row just inside the slab. At u=9.5 or an internal interface use
the row beginning there. Reflect for the upper half.

At the common u=15.5 the limiting available intervals are
14.5≤|v|≤15.5. A chord of length ≥1 would require |v_center|=15.
The inscribed radius-1/2 disk requires |v_center|≤15.5−d<15. Thus
no addition can be centered anywhere in the central band. Nor may a
lower-centered square cross u=9.5: on that line the first retained row
spans the entire host width. The upper argument is identical. In the
lower half T10 covers u≤10d, since x+y≤10 is covered by the closed
stair cells. Therefore every lower addition lies wholly in
**10d≤u≤9.5**. No artificial wall through a free end is assumed.

## A charge on two lines, valid for every bearing

Use the translated lattice u=7.5+ε+j, j integral. Choose generic
0<ε<1/500 avoiding edges of the finitely many squares, so that no
positive-length boundary chord is charged twice. Only j=0,1 can meet
the seam. For one square use c≥s≥0 for the absolute direction cosines
after symmetry and t=(c+s)/2. When s>0 a section at distance z from
its center has length

    max(0, min(1/c, (t−z)/(cs))).

Indeed the two rotated coordinate bounds give intervals of lengths
1/c and 1/s whose centers differ by z/(cs); take their intersection.
If any section hits the plateau, it contributes ≥1. Otherwise let
z≤1/2 be the nearest-line distance. If the second bracketing line
at 1−z is missed, z≤1−t so the nearest chord is ≥(2t−1)/(cs).
If both meet, their lengths sum to that quantity. It equals
2/(1+c+s)≥2/(1+√2)=4d−2. When s=0 one generic chord contributes 1.

Write U=7.5+ε. On the first line only the ten outer tips of T10
appear, centered at v=(2i−11)d, i=1,…,10. Their section halfwidth
is 11d−U, strictly below d. They are mutually disjoint and inside
the host. The second line U+1 misses T10. Total available length is

    2U + 2(U+1) − 20(11d−U) = 182 + 24ε − 220d
                              < 26.485 < 32(4d−2).

So each half holds at most 31 additions and the total is at most
2(55+144+31)=460. The strict comparison uses rational brackets for d
in check.py. Replay without any input data:

    sha256sum -c checksums.txt && python3 -B check.py | cmp - receipt.json
