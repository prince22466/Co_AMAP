# n52 → n53: split-rail and paired-return certificates

Three results, all restricted to their indicated charts:

* At side ≤7.817876, two near-diagonal four-unit rails plus near-axial
  remainder have sharp maximum **52**. The two rail phases, positions and
  orientations are independent; the remaining centers are unrestricted.
* Even at side 7.823, a specified nine-unit bridge plus 44 outsiders
  requires at least **two** outsiders more than .022 radians off axis
  under ±.025 independent center and angular perturbations of the nine.
* In the ±.005 bridge chart, at least **three** of 44 outsiders must
  exceed .010 radians. If 42 near-axial seats return, no additional
  square fits at any bearing. The cap with 42 such returns is attained
  at 7.819088575889535 (above the 7.817875655532302 material gate).

Only the specified 8 or 9 physical roles are retained. Nothing about
outsider labels, banks, centers, or registrations is assumed. The second
and third results are prerequisites, **not** unrestricted n53 impossibility.
No n53 poses were used, and this gives no score gain.

Run from the G9 directory with Python, pandas and the pinned inputs:

    python -B autoresearch/temp8/dotty_1/astra63_railbound53/replay.py /tmp/check53.json
    cmp /tmp/check53.json autoresearch/temp8/dotty_1/astra63_railbound53/proof.json

The receipt includes source hashes, deterministic leaf-tree hashes,
examples and counts. All inequalities are checked with integer arithmetic;
the decimal v20 scores are separate checks on physical controls.

## Physical controls and the changed register

| Control | Paid count | Nonaxial + axial | v20 width |
| --- | ---: | --- | --- |
| Intact | 52 | 8 + 44 | 7.817871363573999 |
| Staggered | 52 | 8 + 44 | 7.817871363574000 |
| Linked | 50 | 9 + 1 + 40 | 7.817871363573999 |
| Shoulder crossover | 51 | 9 + 42 | 7.819088575889535 |

Reference controls are from the paired astra63_rail53 lane. The staggered
control is new here. Starting from the eight intact rail seats, move the
negative half by (−.055,+.015) and positive half by (+.055,−.015).
This changes both the transverse and longitudinal register. Reset both
axial banks to 21-seat corner triangles i+j<6, then pay the two remaining
axial corner posts. Explicit 52 poses are in proof.json. Both halves are
matched to S13 #44–51 up to the stated translation and padding. No
optimization. For all four controls check every pair with interval SAT,
wall containment and four v20 readers (literal decimal, Python float repr,
pandas default and pandas round trip). Minimum raw gap >1e−7. For linked
and crossover also check that the nine actual placements fit the tight
±.005 chart centered in the 7.823 test box; λ=.4 in both.

## 1. Why both translated rails still consume five markers

Each nominal 4×1 slab consists of four consecutive unit squares with its
long axis within .070 radians of a diagonal. Slabs may independently
translate and rotate and use either diagonal. Each of the eight center
coordinates and each bearing may additionally drift by ±.0015. The
outside near-axis class means folded tilt ≤.001 rad modulo π/2.

Use a 7×7 marker grid of pitch z=.999 and common phase p∈[.825,.9989]
in both coordinates. The preceding and following layers lie strictly
outside [0,7.817876]². Every near-axis outsider contains a strictly larger
axis-aligned square than z×z, so owns at least one marker in its interior.

For either slab choose the nearest grid diagonal of its sign. Its normal
distance to the slab midpoint is at most z√2/4. Where the slab-local long
coordinate runs from −1.997 to +1.997, the absolute transverse coordinate
is at most (z√2/4 + 1.997 sin(.070))/cos(.070) < .494086. Consequently
a segment of length ≥3.994 along that grid line is protected, including
the internal seams as shown below. Spacing z√2 gives at least two
markers. Reflect the box if necessary so the first slab uses a positive
diagonal. Its chosen grid line then stays fixed while p changes; markers
on it sweep by √2(.9989−.825). The segment length plus this sweep exceeds
**three** spacings by >.00153. Hence at some common phase the first
slab protects three markers and the second still protects at least two.
They are distinct and unavailable to outsiders, leaving ≤49−5=44.

Seam check: each actual unit contains the nominal aligned square of
half-width .497 strictly, since .497(1+.0015)+√2(.0015)<.5. A protected
point outside the three seam bands of width .006 is in this material.
Inside a seam band the long coordinate has magnitude ≤1.003 and the
transverse magnitude is <.4244. In a disk of radius .025 about the point,
all but a strip of area ≤.006×.05 is occupied by that rail. This omitted
area is less than a quarter disk. Any other unit containing the point
covers at least a quarter disk (choose inward signs in its own axes),
impossible. Two such seam disks at one marker would also force overlap.
Even outside the test box a seam point is impossible since a supporting
wall would cut off at least half the disk. Thus neither wall truncation
nor double-counting nominal overlap is a loophole.

## 2. Coupled nine-role family through the incumbent width

Center the box within [−3.9115,3.9115]². In world coordinates set

    β = π/4 + t,   e=(cos β,sin β),   f=(sin β,−cos β).
    Nine nominal centers = 0 and ±(f + (λ+j)e), j=0,1,2,3.

All nine bearings are nominally β; t∈[0,.315] rad (includes 0…18°)
and λ∈[−1.5,2]. Independent deviations are ≤d for each x, y and
bearing. Depending on d, classify an outsider as near-axial when its
folded tilt is ≤.022 (d=.025) or ≤.010 (d=.005). It contains a strictly
interior axial subsquare of side z=.978 or .990 respectively.

The replay covers the two continuous parameters by closed interval
bisection. The protected half-size in each nominal role's frame is
h₀=.5−2d, since h₀(1+d)+1.415d<.5. In a cell t∈[a,b], λ∈[l,r], take
the transform (x,y)↦(cx+sy,sx−cy) using midpoint cos/sin rounded to
within one microunit. Use h=h₀−.000012−3(b−a). The origin role protects
[−h,h]², the positive roles protect

    [r+j−h, l+j+h] × [1−h, 1+h],

and the others their negatives. Empty ranges trigger bisection. These
rectangles are inside actual material throughout the parameter cell.
Indeed each inverse image has norm <6 (the approximate transform is an
isometry times a factor ≥.9999), so rotation loss is ≤3(b−a) and
coefficient rounding costs <12 microunits. A tip-only wall test uses
the protected h₀ corner at minimum λ, increasing both relevant coordinates
with λ. Its vector has norm <6 and absolute coordinate sum <7.1, so a
wall excess >.000010+3(b−a) excludes the cell. No LP or fitted statuses.

Use families of seven parallel probes, spaced z−.000050, on either
axis. The two outside gaps are strictly shorter than z. Every near-axis
subsquare crosses at least one line through its interior. Intersect the
guaranteed rectangles with each line, rounding occupied intervals
*inward*, and merge. In a free gap [A,B] the capacity is at most
floor((B−A)/z). Summing over the entire box, not separately crediting
the two banks, bounds the near-axis count. Multiple line hits can only
increase this upper bound. The broad chart closes in 283 leaves:
16 outside walls, 6 capped at 38, 31 at 40 and 230 at 42.

## 3. Why the extra two cannot coexist at saturation

The narrow test refines until a wall fails, one family's sum is ≤41,
or the following check succeeds. If 42 near-axial subsquares exist
and a probe family sums to 42, every gap is saturated. In a k-seat
gap [A,B] the j-th subsquare from the left (j from 0) necessarily
contains the common material segment

    [B−(k−j)z, A+(j+1)z] on the probe.

This follows from the lengths of its predecessors and successors,
irrespective of registration. Use these segments from every saturated
family simultaneously. Cover the full possible additional center box
[−3.4115,3.4115]² recursively by four closed subboxes. Reject a subbox
only if every center lies strictly within .5 of a forced segment or
protected rectangle. For each coordinate use the farther endpoint's
distance to the projected interval and sum the two squared maxima.
For oblique rectangles first bound both transformed coordinates and
use .499900 instead of .5 to cover the norm factor. A free unit carries
a radius-.5 disk at any angle, so no additional square fits at all.
A remaining subbox at depth 13 does not certify anything: the parameter
cell must subdivide or the replay fails.

405 verified leaves: 27 fail a wall, 272 cap at ≤41, 106 require the
saturation proof. Those 106 cover 75,754 disk nodes (49,488 terminal
line exclusions, 7,354 terminal rectangle exclusions, maximum depth 12).
No unresolved leaves. Coefficients in all tests use integer intervals
at scale 10^24, Machin / alternating arctan for π/2 and outward Taylor
remainders for trigonometry; line and center endpoints use microunits.

