# n171 → n170: a paired phase filter for a paid register change

A legal 171 at the donor width is a positive control; the target here is
170 at 13.53053390593275. Only the n171 poses were read. **No 170 was
found.** A reversal of the failed admission test would not be a packing.

Run from Co_Kaggle/g9 with Python, pandas and g++ (C++17):

    python -B autoresearch/temp8/dotty_1/astra63_faultbound170/replay.py /tmp/check170.json
    cmp /tmp/check170.json autoresearch/temp8/dotty_1/astra63_faultbound170/proof.json

The receipt pins the S13 source and readers, and summarizes every check.
The line algorithm, chamber proof and physical controls are independent;
the chamber does not assume the lobe hypothesis below or vice versa.

## What must change

Use the centered S13 n171 positions. There are 139 axial units and two
16-unit tilted groups. Describe the upper-left lobe in world x,y; use
the same chart with x and y exchanged and bearing negated for the
lower-right lobe. Each lobe independently has:

* translation x in [−.100,.250], y in [−.250,.250] in its own chart;
* front ranks #10…15 following that translation;
* rear ranks #30…35 following it **plus** a glide g(.8,.6),
  g in [−.0325,.2125];
* each kept square independently free by ±.001 in x, y and radians
  from that registration. The second lobe's labels add 36.

Omit the middle four #16…19 on each lobe entirely. All eight payments
may be re-created anywhere at any bearing. The only other hypothesis is
**at least 138** freely placed units within .0005 rad of axial, folded
modulo π/2. With the 24 specified roles, this covers 24 + 138 + 8 = 170.
No assumption on axial rank, gap, identity, side or phase.

Inside this chart, reaching 170 requires all of the following:

1. Both rear glides strictly above .0775.
2. At least one strictly above .1075.
3. None of the eight vacancies can be paid by a tilted square in its
   previous role, even with ±.001 xy/rad relative to its lobe translation
   (no rear glide).

For each excluded case the cap on near-axis units is 137, hence at most
169 with this inventory. A different family could use more off-axis
units, change front registers, or leave these translation ranges.
The statements do not imply that changing all eight is sufficient.

## Why freely registered return rows still have a joint obstruction

The outer box is relaxed to 13.530534. All line arithmetic uses integer
microunits. A near-axis unit contains an axial square of side z=.999500,
since z(cos(.0005)+sin(.0005))<1. Use 13 parallel probes at

    i p + phase[i], i=−6…6,   p=z−.000001.

The 17 available phases run from +(7p−W/2−.000001) to its negative
(integer interpolation). Choose **nonincreasing** phases as i increases.
All successive spacings are positive and <z, as are the wall gaps.
Every such square must be crossed through its interior by a probe.
Within a line, remove guaranteed occupied intervals, merge overlaps and
charge each remaining gap of length d separately by floor(d/z).
Summing is an upper bound because every square contributes at least once.
A constant phase or a disconnected sum of lengths loses information;
independently minimizing each stripe without respecting phase order
would not be a sound bound.

On the negative six vertical probes count only obstacles of the
upper-left lobe; on the seven nonnegative-index probes only those of
the other lobe. Ignoring any additional blockers weakens the bound
safely. Horizontally exchange the lobes. This gives each lobe two
vectors:

* N[k]: least total charge over negative indices ending with phase
  at least phase[k], computed in increasing index order;
* Q[k]: least charge over indices 0…6 starting with phase at most
  phase[k], computed in reverse.

The updates add a row of costs, then take prefix minima for N, suffix
minima for Q. Combining the two registered lobes A and B gives

    V = min_k (N_A[k] + Q_B[k])
    H = min_k (N_B[k] + Q_A[k])
    upper = min(V,H).

The same arm placements must pay **both** directions. A signature is
discarded only when another is componentwise ≥ it in both vectors,
which cannot lower any paired maximum. The replay compares all surviving
signatures; it never equates the existence of an optimistic vector
with legal material. Only N,Q and their conjunction are used to prune.
Uniform-phase and pooled-length modes are comparisons only.

## Rigorous parameter coverage

The fine cover uses 49 glide marks spaced .005 from −.030 to .210
inclusive. Nearest-mark uncertainty is at most .0025; the larger
component displacement is .002. Add the independent ±.001 center
allowance for ±.003 total, plus ±.001 bearing. Translation cells are
closed, width at most .003; both endpoints of every parameter range
are included. Retain the full nondominated front, also fronts up to
marks .075 and .105 respectively. The three paired caps are:

* first front versus unrestricted: 137;
* second versus second: 137;
* unrestricted versus unrestricted: 138 (relaxation only).

For the eight reuse tests it now suffices to cover g>.0775. Marks .08
through .21 spaced .01 with ±.005 xy and ±.001 rad guards cover this
whole interval. Translation cells have width ≤.005. For each of the
four possible restored middle seats, repeat the profile against the
whole opposite front; transposition handles the other four. Any legal
occupancy with additional seats also obeys this test because those other
seats were ignored. The upper bounds are 137, 136, 137, 137 respectively.

The nominal axes are (4,3)/5 and (−3,4)/5. Check every source role and
its transpose within 10^−12; round signed centers to nearest integer
microunit. With center and rad allowances d,t (microunits / microradians)
take only points satisfying

    |4X+3Y|, |−3X+4Y| ≤ 2,500,000 − 7(d+2) − 3t,

where X,Y are relative to the nominal translated center. This subset
is inside each actual square: in nominal axes allow (7/5)(d+2) for
center offsets and numerical rounding, then at most half-side times
sine of the angular change for cross-axis loss. The 3t term exceeds
the required 2.5t; the extra 2 microunits cover the nominal trigonometric
roundoff as well. Intersect these inequalities over the translation
box by taking worst endpoints in all four affine inequalities. Round
intervals inward. The skip beyond .710 is only a relaxation. Wall pruning
uses the necessary projection .7−angle radius, with the same outward
center allowance. There is no assumption of exact tangency. Nominal
rotated overlap between retained roles may be disregarded in the bound.

## Controls: which failed test matters?

All columns are upper bounds for the axial component, not added unit
counts. "Uniform" uses one constant phase per direction. "Pooled" also
moves slack across disconnected gaps of the same line, for comparison
only. "One" optimizes the nonincreasing phase sequence, but allows the
registration best for that direction without checking the other one.

| Occupied support and box | Pooled | Uniform | One | Paired |
| --- | ---: | ---: | ---: | ---: |
| All 32 donor tilts, donor width |139|139|139|139|
| Same 32, material box |135|129|124|124|
| 24 without middles, material box |143|135|131|131|
| 24, lobe shifts and no rear glide |147|140|140|137|
| Real glides .2 and .2, 24 |144|138|138|138|
| Same real glides, restore the 8 old middles |136|131|131|131|

The first three lines use exact axial targets (z=1), a one-microunit
location guard and donor box rounded up to 13.571430 for calibration.
S13 **171** passes all 14,535 raw pair checks, walls, and literal decimal,
Python float repr, pandas default and pandas round-trip v20 paths at
13.571428571428584. Its true 139 axial units meet the first bound.
For the fourth line the common drift allowances are increased to ±.006
xy and ±.002 rad with z=.999500. This row demonstrates why bearing
or arm-by-arm accounting alone fails. The full fine glide sweep covers
957,411 translation/mark cells per lobe, represented by 20, 21 and 30
nondominated signatures in the three cumulative fronts.

For the last two rows take translation (−.0985,−.2425) in both local
charts, glide .200 for each rear rank, and multiply the final centers
by 1.0000002 for margin. A ±.000003 location guard covers the padding.
Both 24- and 32-seat cores pass all raw SAT, wall and four v20 readers.
The first has support for a **relaxed** 138 axial units, not a witness
that they fit. In fact putting the old eight back is physically possible
within the tilted core but kills the prospective axis return. These
are deliberate partial controls at identical registration; neither is
a 170-seat assembly.

## A concrete all-bearing alternative

Independently reconstruct the partner's 14-seat tilt motif in each
arm. C=13.530527, L=95/7. In [0,C]² place 36 lower-left and 63
upper-right donor seats from #72…170, the first on the old lower-left
and the rest on the new upper-right walls. Upper-left axial seats
#3…9,20…29 follow their native corners of the C−8 by C−6 arm above
y=6. For the 14 new tilted seats (u,v) are exactly the tenths listed
in verifier.py; world (x,y)=(.8u−.6v,6+.6u+.8v) at the donor tilt.
Transpose and negate the angle to make the lower-right arm.

This gives 99 + 2(17+14) = 161. Pay the additional three shoulder
centers (5.030527,6.5), (4.030527,6.5), (5.030527,7.5), all upright,
plus their transposes. Expand all centers by 1.0000002 and add .000001
per coordinate. This gives a **hard 167** at 13.530529506105413,
13,861 strict pair checks and all four parser routes. None of the
remaining guards is used as a claim about general two-lobe arrangements.

The all-angle throat upper uses the larger [0,13.535534]² box.
Motion bounds are independent per retained x, y and radian. Rebuilt
units are free to go anywhere and at any angle, not just into the throat.

* 161 held ±.070 xy, ±.010 rad ⇒ at most 6 free, total 167.
* Also release (3.5,−.8),(4.5,−.6) on both sides: 157 held ±.030 xy,
  ±.010 rad ⇒ at most 10 free, total 167.
* Same 157 held ±.070 xy, ±.010 rad ⇒ at most 12 free, total 169.
  That last number is an upper bound only.

## Continuous exclusion, not a sampled angle menu

The code divides the full center domain in each hand into closed
.060 fine squares clipped at the border, grouped 8×8. A group has
diameter <1, so at most one unit center fits. Each fine square carries
a 64-bit set of still possible **whole intervals** of orientation modulo
π/2. Disk containment, wall support and both pairs of separating axes
prune only proven incompatibilities. Held-held constraints may be relaxed.

For unit bearings α, β the separation threshold along a face normal
of either is .5 + H(α−β), H(t)=(|cos t|+|sin t|)/2. Against a kept
unit, use the lower threshold from the closest folded angle difference
given both allowed radii. Let A,B bound absolute projections of a
relative position box on a nominal axis and its perpendicular. The
maximum under a rotation by at most t is ≤ max(A,B)+t min(A,B).
The wall test uses minimum H in the whole bearing interval. For disks,
a maximum gap below 1 on one coordinate forces a minimum on the other;
contract coordinate ranges only if one order is impossible.

**Endpoint rule for two free units.** The angular bins have half-width
h=π/256. Suppose an actual separation uses a normal inside the first
bin. For *distinct* bins and fixed second bearing, the signs of both
relative projection components are constant on the first bin (zeros
at endpoints are harmless). Thus separating projection minus H is
linear in the normal there, and must attain ≥ .5 cos(h) at one of
the two endpoints: the interior unit normal is a positive combination
of the endpoint normals with coefficient sum ≤ sec(h). For the same
bin simply use separation ≥1 and endpoint threshold cos(h). In either
case it is safe to use the weaker common rule at each endpoint:

    max projected distance ≥ .5 + min H(endpoint−second bin) − .000090.

The minimum H uses the nearest angular endpoint, or zero difference.
For angular endpoint k the bins at distance ≤j steps are k−j−1…k+j
cyclically. Test both endpoint normals on both squares, retaining every
bin with any compatible counterpart. This avoids charging both the
largest normal drift and the most favorable bearing drift independently.

trig enclosures are integer intervals at scale 10^24. Machin with
alternating arctan remainders encloses π/2. The first omitted cos/sin
terms after degree 24/25 on [−1,1] are <10^−24. C++ arithmetic is in
microunits. Normal components are checked to <.51 microunit; maximum
free/free projection loss is <2×12.536×.51+1 <14 microunits, including
the floor. The endpoint loss 1−cos(h) <76 microunits, sum <90.
The retained-role threshold deducts 48 microunits, covering the ≤2
center rounding loss, normal error, integer floors and turn correction.
Disk contraction adds 2 microunits to held center radii and checks
square roots downward in integers.

Group DFS enumerates each possible selection in descending order.
A surviving cell must have a supported mate in every other selected
group. Iterate this pruning to a fixed point. Before adding another group,
greedily partition remaining groups into classes such that two masks in
the same class have no possible pair. At most one further unit can be
counted per class. Prune only if the total falls short; early stopping
once enough classes appear is safe since it does not prune. This uses
at most thirteen class bits and no approximate optimizer. At full selections,
retry disk and SAT checks on coordinate hulls and unions of surviving
bins, then split a cell mask into two nonempty subsets and try both.
Single-cell leaves may undergo coordinate bisection. A surviving tuple
at .0004 or any budget hit fails the proof.


The final throat checks closed by group pruning alone: 3,952 surviving
fine cells in all, 3,840 DFS visits, no full selections and no unresolved
branches. The sharp paid controls do not establish that the wider
upper bound 169 is attainable.

