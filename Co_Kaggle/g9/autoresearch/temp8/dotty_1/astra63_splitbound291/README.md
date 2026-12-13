# n291: the five-unit split edge is at least two bearing changes short

Run from the G9 directory: `python -B autoresearch/temp8/dotty_1/astra63_splitbound291/replay.py /tmp/check291.json`
and compare with `proof.json`. Single thread; needs C++17, pinned S13 and
v20 readers, pandas. No outside poses, candidate fitting, or solver status.

## Result and scope

Take one complete 5×5 panel A and one 4×5 panel B, both tiled by unit squares at
45° to the box. In B the shorter dimension runs on s=x+y; reflection gives the
other orientation. Translate both panels **independently anywhere**, including
placements overlapping in both world projections. Individual core tiles may move
within the guard below. In side ≤17.53053390593282 let U be near-upright
units outside these panels and E the rest. No restrictions on their centers,
contact topology, or division into sides; E can have any angle.

* **45 + 5 + U ≤ 289** when the five removed edge squares are the only
  regenerated nonuprights. No restriction that they return to the missing edge.
  The argument is an upper bound, not a 289 witness.
* **291 needs E ≥ 7** even after either whole panel moves independently.
  If E=7, at least four of these units must lean more than 27° from world upright.
  When the two core projections are disjoint on both axes, E ≥ 9 at 291.
* On the closer overlapping branch with physical centers (4.15,4.4) and
  (7.38,9.63), U ≤ 235, hence E ≥ 11 for 291. On the nominal original
  register after removing #105..109, U ≤ 229, so E ≥ 17 for 291. These
  two fixed-center bounds use the first guard below.
* This does **not** close 291 generally. It requires the two specified
  cores, not arbitrary 45 tilted units. It is not a two-intact-panel bound.

Two alternative independent guards, not additive. Angles are in radians
modulo π/2 and each center tolerance is per coordinate.

| Guard | Each of 45 core tiles in x,y,angle | U distance from upright | Scale λ | Relaxed W | H,K |
|:---|---:|---:|---:|---:|:---|
| wide_receivers | ±.0005 | ≤.0001 | 1.0001 | 17.53230 | 3.5333, 2.8262 |
| wide_panels | ±.0010 | 0 | 1 | 17.53054 | 3.53103, 2.82392 |

## Physical control

The owned n291 S13 uses 241 uprights plus two complete 5×5 diagonal panels.
We retain #40..64 and #110..129 (all labels zero-based); #105..109 is
a real connected row, each original member touching its successor where
present and its own #110..114 mate. It also contacts six exterior unit
posts (#68,71,73,74,84,88). The control verifies the register, extracts
all near contacts on the edge, and checks all 42,195 pairs.

Unchanged S13 decimal width is 17.53553390593281816; the default-pandas
round-trip fails overlap, while the other three routes pass. A calibration
copy with centers expanded by 1.0000002 has positive SAT and wall slack
and all four v20 readers pass ≤17.53553721304. This is a wider control,
not a new result. At W=17.53555 the nominal split-core row bound with
valid adjusted phases leaves room for the original 241. The fixed material
test instead yields losses [60,52,60,52]; the closer one [54,45,45,52].

## 1. Replacing mobile core tiles by solid inner rectangles

Work initially without scaling. Let g be the held tolerance, ρ=2.2g.
Every point in a nominal tile is within distance ρ of a corresponding
actual point (translation ≤√2 g, rotation displacement ≤g/√2).
A nominal panel is a rectangle in s=x+y,d=x−y, of half-widths
(5/√2,5/√2) or (4/√2,5/√2). Decrease both half-widths by 2ρ.

This inner rectangle is solid for the purpose of excluding every other
unit, despite possible jitter holes. If a point in it were interior to an
outside unit, move that point a fraction 2ρ of the way to that unit's
center. Each s,d coordinate changes by at most 2ρ, so the new point is
in a nominal panel tile. Its distance to the outside unit's boundary is
strictly greater than ρ, contradicting the actual corresponding tile point.
The inner rectangle is likewise inside the box: a violation at a wall
would let us move outward by more than ρ inside the nominal panel, again
contradicting the actual point. Two such inner rectangles have disjoint
interiors. Otherwise take a common point and, in the orthonormal coordinates
s/√2,d/√2, move it at most 1.1ρ on each axis to make its depth in A's
inner rectangle at least 1.1ρ. It remains in B's nominal rectangle since
1.1ρ<√2ρ. The corresponding actual B point lies inside A's inner rectangle,
already ruled out (a boundary point there also implies interior overlap).

Scale the whole chart by λ. A U tile now contains a concentric upright unit:
|cos θ|+|sin θ|≤1+|θ|≤λ. Each E tile can be replaced by its concentric
original-bearing unit. Relax the scaled box upward to W and the panel
half-widths downward to H,H and K,H. Rational checks in replay.py include
the stronger inequalities H<5/√2−2ρ, K<4/√2−2ρ even before scaling.
For the nominal fixed check the ideal centers are A=(a,a), B=(b,b),
a=2.5+5/√8, b=a+9+1/√8. After scaling, two more microunits are subtracted
from each s,d half-width to absorb the rigorously bracketed center rounding.

## 2. Two kinds of load and an angle-independent mixed charge

The phase pairs (f₀,f₁) are (.5325,.9998) or (.531,.99954) respectively.
Each defines 17 horizontal and 17 vertical lines, j+f, j=0..16. Both
exterior gaps are strictly below 1. A generic infinitesimal phase
perturbation avoids the finitely many exact tile-boundary coincidences.
Every U then owns one full unit chord per line family and one interior marker
per 17×17 phase grid. Count **lines**, not independently fitted half-rows:
on each line remove the solid panel cross sections, then sum floor(gap)
over the real connected gaps between walls and both panels. A chord of
length at least 1 takes one capacity unit. Define Yᵢ as 289 minus that
capacity on horizontal family i, Xⱼ analogously on vertical j, and Mᵢⱼ
as the number of grid markers strictly inside either panel at phases y=fᵢ,
x=fⱼ. Infinitesimal perturbations cannot increase the gap floors at a
positive cut length, and strict interior markers persist; zero-length tips
are ignored. Put

    L = max(Y₀,Y₁,X₀,X₁)
    T = max over i,j of [Mᵢⱼ + Y₁₋ᵢ + X₁₋ⱼ].

For a unit at folded angle θ∈[0,π/4], c=cos θ, s'=sin θ, a line at
offset less than r=(c+s')/2−cs' carries a full chord. This follows from
the sloping chord length ((c+s')/2−|offset|)/(cs') and plateau 1/c;
upright is immediate. The minimum r is (√2−1)/2>.207. Suppose an E unit
pays neither complementary full chord, for y phase 1−i and x phase 1−j.
Consecutive lines of the two interleaved phases are <.533 apart. On both
axes the other phase is therefore within .533−.207=.326. The resulting
(i,j) marker is in the open radius-.5 disk, since 2(.326)²<.25. It must be
an actual grid marker: any line outside the finite grid is >.5 from the
center. This remains true under sufficiently small perturbations.

For this triple each U pays three units, each E at least one regardless of
position and angle. The marker may not be shared by disjoint interiors.
Thus

    U ≤ 289−L,                 3U+E ≤ 867−T.

For 291, E=246−U. The primary sweep gives L≥49 and T≥142 in every
chart. Hence 2U≤479, or U≤239, E≥7. With disjoint projections T≥146,
giving U≤237. In the unrestricted translation chart some axis has summed
loss ≥97 across the two phases. At E=7 and U=239 it can pay at most
578−97−478=3 extra full chords. At least four E therefore avoid both
phases on that axis. But θ≤27° gives r>.2665 by Taylor bounds in the code,
strictly more than the maximum nearest-phase distance. Thus those four
must tilt more than 27°.

## 3. Exact continuous translation cover

All geometric comparisons after relaxation are integer microunits.
By swapping x,y and rotating the entire box by 180° if necessary we can
assume Δs≥0, Δd≥0 from A to B, preserving the short axis on s. We choose
the probe phases in this transformed box. Separation requires Δs≥H+K
or Δd≥2H. Either makes B rightmost on rows with two cuts. The first
makes it uppermost on shared columns, the second lowermost. Check both
branches when both apply.

Reduce each center to s∈[0,2], d∈[0,1] via integer x,y translations
(the shifts of s,d have like parity). The resulting x∈[0,1.5], y∈[−.5,1].
The physical center distances in x or y are ≤W−H−(H+K)/2<11.
Since Δx=(Δs+Δd)/2>3, the relative integer shifts x=1..13, y=−13..13
cover all possibilities. Retain all interval charts for which the
separating branch is not definitely impossible. No feasible-center or
contact assumption is inferred from this relaxation.

`slabs` partitions the two phase coordinates using breakpoints near
floor transitions. No exact transition list is required: the closed cells
tile the whole domain. For each cell [s,t]×[d,e] every panel placement
covers at least the inner row interval

    l = max(t−z−h, z+e−H),   r = min(s−z+h, z+d+H)

on line y=z, with h=H or K. Columns replace [d,e] by [−e,−d].
Ignore l≥r. Marker counts use strict interiors of these intervals.
For one active panel the line loss is 17−floor(l)−floor(W−r).
For two ordered panels it is

    17−floor(l₁)−floor(l₂−r₁)−floor(W−r₂).

The integer translations along a line cancel in both formulas. Perpendicular
translations remain in the row indices. All potentially active local rows
are in the scanned −6..6 range; in a genuine placement rows with positive
cuts fall inside the 17 physical probes. The separate-projection sweep
uses strictly disjoint rows, the joint sweep uses the actual shared-gap
correction. Nonphysical charts retained by the necessary tests weaken the
bound only. Each guard covers 450×450 cell pairs and 41,926,070 joint
cell/relative-shift/separating-branch combinations.

## 4. Tightening the five-unit boundary

The base T=142 alone gives only U≤240 at E=5. For **every** primary chart
with L=49 the verifier therefore requires L≥50 or T≥143 after refinement.
It tests the two base phases and, for line loss alone, six additional
phases f₀+floor((f₁−f₀)t/12) in microunits for t=1,3,…,11. Remaining
boxes split on the widest of their four phase coordinates into two closed
halves, to depth at most 12. Each guard needed 356 splits; zero unresolved
leaves. The 4,859 or 5,349 initial borderline charts produce 5,215 or
5,705 verified leaves respectively. On each, either U≤239 directly,
or 3U+5≤724 forces U≤239. Thus the five-unit family caps at 289.
The primary and refined bounds are both saved to make the distinction
auditable. No claim of attainability, no score improvement or upload.
