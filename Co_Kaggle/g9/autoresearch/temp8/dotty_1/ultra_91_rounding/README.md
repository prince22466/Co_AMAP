# n91 soft-to-rigid: flat chords do not disappear at equal-area softness

Geometry-only audit of a single owned exact near-miss, side
10.000004009311043, and its five archived disjoint ten-label vertical
chord groups. No pose fitting, new candidate, output submission, or
external coordinates. The shape family is the square, γ=1 case of
the inradius-preserving continuation in [Nakajima, Soft-to-Rigid,
Sec. 3](https://arxiv.org/html/2610.14463v1): τ=2r. The result is a
scope-limited diagnostic, not a result about the overall search method.

## Two models and what survives

Use `K_r=(1−2r)Q⊕rB`, where Q is a genuine unit square, B the unit
disk, and `0≤r≤.5`. With `q=|cos(α)|+|sin(α)|` in a unit-normal
direction, support is `[(1−2r)q+2r]/2`. It falls only by `r(q−1)`,
exactly zero on a flat face normal, and the .5 inradius never changes.
The equal-area uniform square has side
`s(r)=sqrt(1−(4−π)r²)`, reducing even axial supports.
Scaling both centers and shape by s produces a valid soft-only
similitude from the owned hard input, with unchanged neighbor roles.

* At target side **9.98**, the equal-area control reaches the soft
  gate at **r=.0682353511**, moving each center component by at most
  **.009002** in the archived frame. The same center motion creates
  **40/45** adjacent-chain inscribed-disk overlaps if one keeps the
  rounded model's .5 inradius **or if one restores true units**.
* At r=.0682353511, all **five** original ten-unit chord locks in the
  rounded model are still guaranteed under independent ±.10 rad tile
  bearings and .020 horizontal center change about an arbitrary common
  translation for each group. The weakest group's guaranteed lock
  does not disappear before **.0941072794**; other floors range
  **.3732330307–.4234532935**. Crossing a floor makes the certificate
  inconclusive, not the geometry feasible.
* At r=.5 (disks), four ordered chains already require >9.98 at
  frozen original x coordinates. The side lower bounds are
  **9.99544810, 9.99038540, 9.99863168, 9.99984349**. Allowing .020
  independent x changes still leaves three of those chains above 9.98.
  The four individual necessary motion radii are **.01406332,
  .02146927, .02772677, .03129687** (sorted). Neither disk feasibility
  nor a packing at r=.5 is asserted.
* With no horizontal motion and the original bearings, just reaching
  the much smaller improvement gate 9.99995 already requires rounding
  past **.49788891** from the tightest chain alone (nested rounded
  excluded-set certificate). A fitter is not justified by a
  microscopic-radius analogy to the equal-area square.

For a goal at 9.98, conditional on ±.10 rad orientations and retaining
label order along each group's y chain, add disjoint-group lower
bounds on the smallest per-group maximum absolute x-shift around a
freely chosen common group translation. At r=0, matched area radius,
r=.20, .35, .40, .45 and .50 they sum to **1.78427411, 1.44480184,
.87463367, .27763117, .10910616, .09455623, .09455623**. This is a
sum of group relative budgets, not one tile's absolute movement.
The hard r=0 part agrees with the existing chord certificate and
does not rerun an old hard packing search.

## Why a changed feature alone is not progress

With identical upright bearings and fixed vertical center gap
`1−ε`, two rounded squares require transverse center offset ≥1
if r≤ε/2 and otherwise at least
`1−2r + sqrt(4rε−ε²)`. This follows exactly from the exclusion
square of half-side 1−2r dilated by a disk of radius 2r. As an
illustration, shortening nine identical pitches by ε=1/450 covers
side 9.98 when end radius supports remain one. At matched
r=.0682353511 the transverse offset is still **.88805680**;
even full disks require **.06662962**. The audited chains instead
use their actual unequal projected steps and impose no equal pitch.

Each archived neighboring pair also has an exact frozen Minkowski
core face test. Support loss on its selected old face is at most
**2.173e−7** over all 45 serial pairs at the matched area radius.
Nevertheless a near-degenerate pair 78–77 changes its closest core
feature description already at **r=.004487489689**. Its true common
group chord remains certified under the above guard to r=.37323303.
Counting changed facet/arc labels as a rearrangement would give a
false positive.

There is genuine but local softness at certain mixed-bearing
interfaces. Of 22 external near contacts (old SAT gap <.001), **8**
gain >.010 of separation along an archived normal at matched r,
max **.02284595** at 49–61. All eight touch only two of the five
groups (headed by labels 27 and 58). This is an exact pairwise
normal clearance difference, not a common path for all pieces or
evidence of a real old-neighbor exchange. Nothing here rules out
a larger correlated release or tilt redesign.

## Proof primitives

* A near-upright tile has a common vertical section with both
  intersections on opposite unrounded horizontal-like faces when
  `|x−x_i| ≤ (.5−r)cos|θ_i|−.5sin|θ_i|`. The chord length is
  `1/cos θ_i≥1`, independent of r. Use the worst archived
  angle ±τ and endpoints after independent x shifts; pairwise
  interval intersection gives one common line for all ten.
* For ordered centers, the true unit exclusion disk requires
  `y_j−y_i≥sqrt(1−(x_j−x_i)²)` when the x-separation is <1.
  Sum along a chain with the two end wall supports. At fixed
  archived bearings, improve that disk floor using each true
  rotated inner square's inscribed axial square of side
  `(1−2r)/q(θ_i)`. Its pairwise Minkowski sum, dilated by
  `2r`, gives an exact rounded-rectangle section in x. A positive
  y order forces the upper arc. These are lower bounds at the
  stated x budgets. True rounded shapes are nested by support,
  so testing a radius r rules out every smaller radius under
  the same conditions even though the axial comparator is only a
  lower enclosure. Order can be assumed explicitly or ensured
  by small (<.49) independent y motions.
* The exact frozen-face exit formula puts the orthogonal projection
  of the relative center inside its current scaled core edge.
  If the original tangent span is [l,h] with tangent displacement b,
  the core span scales to (1−2r)[l,h]. The first equality on the
  b side is the exit radius. Neither adding the common radius
  2r disk nor registering that projection's exit exchanges
  the two tile labels.

**Future hardening pass criterion:** consume work only if enough
relative motion reaches more than the easiest tilted-neighbor
doorways. Measure absence of all five hard chord obstructions at
restoration, not drop in soft loss or feature changes. Then require
the fully restored unit-square layout to pass the pinned checker
and all four parser routes at the desired width, separately from
any equal-area control. Use disks/rounded pieces only as an
intermediate search hypothesis.

## Replay

From `Co_Kaggle/g9`:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m autoresearch.temp8.dotty_1.ultra_91_rounding.rounding autoresearch/temp8/dotty_1/ultra_91_rounding
python -m autoresearch.temp8.dotty_1.ultra_91_rounding.audit autoresearch/temp8/dotty_1/ultra_91_rounding
```

The audit reconstructs supports from the saved input's decimal
strings with directed 52-digit intervals, checks 45 internal
faces, all 2,050 cross-incident pairs, and reruns the four
pinned parser routes on the **existing** n91 near-miss. No
rounded or uniformly softened shape is passed off as a v20 witness.

## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xJf autoresearch/temp8/dotty_1/check_0843/rounding-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `d7b91f758fddccfa3de244257a2bbbedc0c0e792a295fc8188e25a123ef50c74`. The 2.5 MB n19 receipt is reproduced by the commands above rather than stored; its digest is pinned in the compact `outcome.json`.
