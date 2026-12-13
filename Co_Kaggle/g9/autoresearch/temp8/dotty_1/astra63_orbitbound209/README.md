# n209 · the orbit is a stress, not a symmetry assumption

**Result.** No new packing or score. Using only the owned submission 13 rows for 209,
I isolated six edge-disjoint pressures and a separate winding constraint. The
fixed signed-support chart at a common oblique pitch cannot beat 14.94132244125928.
More importantly, even if supports are allowed to switch, the following
subsets alone cannot be kept at the requested widths:

|width at most|retained labels|independent center box per role|nominal oblique magnitude β|independent angular error|
|---|---:|---|---|---|
|14.936323|45|±.115 x and y|[.26,.312]|±.00033|
|14.936323|169|±.076 x and y|[.20,.46]|±.000060, except orbit 151 ±.004|
|14.82|45|±.11 x and y|[.26,.43]|±.007|

Angles in radians; each tilted role has nominal bearing −β and each axial role
nominal zero, folded modulo π/2. There is one shared β per test, but every
center and angular error is independent. The 45-label tests each work twice,
on the two opposite-arm pairs. These sets intersect only at #103–106 and #179;
either one is an obstruction alone, not an additive tile count. All labels not
required in each test can be removed entirely. This excludes small symmetry
breaks, not arbitrary 209, new arm ownership, or a wider orientation field.

Replay from Co_Kaggle/g9:
```
python -B autoresearch/temp8/dotty_1/astra63_orbitbound209/replay.py /tmp/check209.json
cmp /tmp/check209.json autoresearch/temp8/dotty_1/astra63_orbitbound209/proof.json
```
No optimizer. Rational polynomial proofs and fixed-point outward integer intervals
(scale 10^24, Taylor remainder in verifier.py) are independent of floating solver status.
The source is 97 oblique plus 112 approximately upright. All 21,736 SAT pairs
verify with strictly positive lower bounds and all four pinned v20 routes pass at
14.941322441259507 rounded up. Shrinking just the centers by .99959 puts the
bounding width under the material gate but leaves 461 certified overlaps. An
alternating sector displacement (mode 2, .00038 along each local x with opposite
sign in adjacent arms on labels 0…87) still leaves 458. All four routes reject
both negatives. These are calibration failures, not the proof.

## Coordinates and directed supports

All labels zero-based. Subtract the source position of #179 to set the reference
centers; new positions are relative to the center of the test box [−h,h]^2.
The 52 label quartets plus center in replay.py define a permutation ρ, not a
claim that the literal donor or candidate is exactly symmetric. For any label
i write p(i,j)=R^(−j) p[ρ^j(i)], where R is a positive quarter turn. Its
local coordinates are x,y and u=e·p, v=f·p, with e=(c,−s), f=(s,c),
c=cos β, s=sin β. Thus x=cu+sv. In particular v(ρi,j)=u(i,j+1),
u(ρi,j)=−v(i,j+1). The actual center p[179] can be displaced.

edge_paths() lists every arm, adjacent label pairs directed along R=+x,
W=−x, N or T=+y, E=e, F=f or their negatives. L- means +x starting
at the left wall. A signed support means only that the indicated projection
separates; slack is allowed. Its required distance for nominal unit squares
is 1 for equal types and k=(1+c+s)/2 for mixed. Axial wall clearance ≥.5.
For the main lists A48,A80,B,C0,C48 all the indicated projected distances
and wall contacts are within 1e−11 of equality on the donor at its nominal
angle. The auxiliary and cap lists below are only for the mobile test.

## Fixed signed directions: exact quotient, unrestricted non-symmetric centers

Use the following abbreviations:
```
T = h−3.5−k
a = 4+k+c(5.5−h)+s(2.5−h)
b = 2+k+c(7.5−h)+s(.5−h)
m = 3+k+c(6.5−h)+s(1.5−h) = (a+b)/2
P = c m + 5s − T
```
For A48, the axial bank gives x172≥5.5−h, y172≤h−2.5.
From #172 to #176 then #60,56,52,48 in direction e, u48≥a.
The f chain #47,40,36,16,48 gives v(48,j)≥4−u(44,j−1).
For A80, x194≥7.5−h, y194≤h−.5. The e chain to #180,84,80
gives u80≥b. The f chain #45,41,29,8,56,68,80 gives
v(80,j)≥6+u(44,j+1). Each exits through four axial wall seats, so
x48 and x80 are at most T. Pairing A48,j with **A80,j+2** cancels the
same u(44,j−1), not an assumed mean. Each of four independent sums requires
2P≤0.

B has x168≥6.5−h, y168≤h−1.5. The e chain #168,76,72,68,64
gives u64≥m; x64≤T via #159,125,103,201. The f chain
#179,44,32,12,52,64 gives v(64,j)≥5+v(179,j).
Opposite center projections cancel exactly, hence 2P≤0 separately on
each pair of opposite arms. The code counts **40 distinct pairs per pressure,
240 in total, no shared edges**. Thus when P>0 at least six signed
separations must fail (one in each pressure), in at least two distinct
quarter-turn orbits: one A orbit cannot also hit B. This is not six
distinct moved squares. At the gate this applies through tan(β/2)≤.175,
including the source pitch.

The third closure C opposes increasing β. Put d_j=u(16,j).
#41→32→16 and #40→36→16→48 imply d_j≥5−v(48,j+1), while
s v(48,j)≤T−ca. At #0, u0≥d_j+2 and v0≥4−d_(j−1) (via #11
and the preceding #8→12→16 arm). Its exit through #171,135,190 imposes
```
 c d_j − s d_(j−1) ≤ −p0,      p0 = 2c+4s+2.5+k−h.
```
This is the cyclic operator with Fourier multipliers c−s exp(−iπr/2),
r=0…3. For β<π/4 even alternating and quadrature modes have no kernel.
Using the maximum d (or the mean) and the lower constraint yields
Q=s p0+(c−s)(5s+ca−T)≤0. For s=0 use P only. For c=s the summed
cycle still gives Q≤0. The proof does not set the nonzero modes to zero.
Breaking only one local C48 lower bound is not a solution when Q>0
and all C0 exits stand: every d_j is bounded above by the bound on the maximum.

At h=14.94132244125928/2, rational Bernstein coefficients show P>0 up to
a rational split near tan(.311947506178301/2) and Q>0 from that split
through tan(π/8). With t=tan(β/2), clearing (1+t²)^2 and (1+t²)^3
respectively gives polynomials of degree at most 4 and 6. The split is
a chosen rational number; its trigonometric accuracy is immaterial.
The outer endpoint 5/12 exceeds √2−1. At h=14.936323/2 there is even
an overlap [.16,.175] in t where both pressures are positive. All pressures
become only more restrictive if h decreases.

## Mobile, changing bearings; all separating choices on the checked pairs

For each table row replace every retained square by its independently
inscribed nominal square of side z=1−angular_error. The #151 quartet in
the wide test uses w=.996z. Containment follows from side·(cos δ+sin δ)<1
at the endpoint of the allowed absolute deviation. This step only relaxes
the problem. Below k=(1+c+s)z/2, X=h−3.5z. Symbols y_i in numerical bounds
use the outward hull over all rotated references and the ±position box.

admissible() covers the β interval by closed cells and checks all signed
SAT normals of every required pair using interval dot products. The result
is an overlist: all alternatives not mentioned below have strictly insufficient
projection. The remaining alternatives can occur in any combination. Nothing
is inferred by treating their individual feasibility as joint feasibility.

1. For B and cap, x168≥6.5z−h, y168≤h−1.5z. #168→76 can be E or +x.
   Thus
```
u64 ≥ D = 3z+min(c(6.5z−h)−s(h−1.5z)+k, c(6.5z−h+k)−s y76).
```
   #64→159 could use +x, E or F. But x159≤X and, crucially,
   y159≤h−2.5z via #159→147→184. E is excluded by D>cX−s y159−k.
   The two others give
```
v64 ≤ V = max((X−k−cD)/s, sX+c(h−2.5z)−k).
```
   The two 45-role tests and the low [.20,.34] part of the wider test
   certify V<5z. This contradicts the opposite f arms, regardless of
   displacement of the center. For the other intervals, they still require
   v(179,j)≥5z−V by the arm opposite j.

2. In the remaining intervals #176→172 may switch from −E to −x.
   Then
```
u48 ≥ G = 4z+min(c(5.5z−h)−s(h−2.5z)+k, c(5.5z−h+k)−s y176).
```
   Through .373, #48→155 can be +x or F. Its upper bank forces x155≤X,
   y155≤X via #159,147,184. Hence v48≤U=max((X−k−cG)/s,(s+c)X−k).
   Above .373 use #48→151 instead: #151→139→129→197 gives
   x151≤X+(z−w)/2. E is impossible since
   G>c(X+(z−w)/2)−s y151−(z+(c+s)w)/2. Only +x remains, forcing
   x48≤X−k (the w terms cancel), hence v48≤U=(X−k−cG)/s.

3. In both intervals U+V<9z. This kills the potential F detours on
   #41→32 and #32→16. Indeed v32≤V−3z from B, and v32≥7z−V by the
   center bound. If #32→16 uses F then v48≥v32+2z≥9z−V. If #41→32
   uses F, v32≥u(40,j+1)+z≥u(44,j+1)+2z≥6z−U. The last inequality uses
   #47→40→36→16→48 in j+2; the extra #44→40 link is checked in aux.
   Both are contradictions. Thus the original lower bound d_j≥5z−U
   holds for **every** arm.

4. In the sector with greatest d, #0→171 uses +x or E. These respectively
   give
```
d ≤ (h−2.5z−k−2cz−4sz)/(c−s)    or    d ≤ c(h−2.5z)−s y171−k−2z.
```
   Both are strictly below 5z−U. This closes all the enumerated alternatives,
   not only the donor separators.

guard() bisects until the lower bound for each required positive difference
is strictly positive; it aborts on unresolved cells. proof.json records leaf
counts and minimum integer margins in the order used in lim(). No construction
or score claim follows from moving outside the certified charts.
