# Exact rational grain-boundary interlock

**Density gate only.** No count was reserved, no fit was started, and no
outside configurations were used. Two unlike tilted lattice fronts really
can interdigitate better than a straight partition. This is a local
mechanism, not an improvement over S13 in a finite square.

## Construction and exact phase minimization

Use a primitive Pythagorean direction `(p,q,d)` for each square lattice:
the local basis is `(p,q)/d, (-q,p)/d`. Every signed vertical layer is
at an integer multiple of `1/d`, and its points have horizontal period
`d`. The upper grain retains layer indices at and above zero; the lower
grain retains at and below zero. A relative translation consists of
horizontal phase `s` and downward separation `h`. Their physical repeat
is `T=lcm(dA,dB)`; the constraint pattern for `s` has period
`gcd(dA,dB)` because cross-grain differences use integer combinations
of the two horizontal periods.

At fixed phase, approach the lower grain monotonically from arbitrarily
far below. Each potential colliding pair has an exact rational Minkowski
octagon. Its upper graph determines the first safe stopping height.
The maximum of those graphs is the terminal no-intersection height;
enumeration only needs the boundary layers that can geometrically touch.
Each upper edge is rational affine over its own interval. Across all
edge events we minimize their upper envelope using the active largest
line of each slope and every line-line intersection in the interval.
An extreme Minkowski x tangency cannot interpenetrate and is treated
as a genuine open endpoint, unlike an internal graph breakpoint.
This is an exact optimum over phases **for terminal normal insertion**,
not a claim about disconnected offsets reachable by tunneling or any
free moving grains.

If `W=1/(2dA)+1/(2dB)`, the seam void per unit length is exactly
`h−W`. In a symmetric window about a lattice's zero layer, 180° rotation
pairs all strictly positive and negative layers. Over one continuous
physical period that zero layer contains `T/d` full unit tile areas.
The upper half-lattice therefore has excess area `T/(2d)` over a
flat halfplane at zero (and symmetrically for the lower half). Only the
finite common seam collar can be uncovered. This identity also explains
why any admissible separation must satisfy `h>=W`, a valid lower bound
used to discard far pairs.

The same-bearing axis, d5 and d13 controls reach exactly zero waste.
An upright half-lattice fills an entire geometric halfplane outright,
so it cannot interdigitate with any tilted half-lattice. This gives
zero savings in all five axis/tilted comparisons and is not just a
numerical observation. Unlike non-axis directions do interdigitate:
`(4,3,5)` versus `(24,7,25)` saves exactly `217/585` area per unit
seam over a straight cut at physical period 25; turning the latter
the opposite way saves `39/100`. Counter-rotating `(4,3,5)` reduces
the same cost by `5/8` at physical period 5.

## Finite exact crop and area gate

At each fixed analytically optimum phase/separation, allow all common
translations consistent with the seam height in the middle half of the
box. Every contained tile contributes on a closed axis-aligned rectangle
in that translation domain. A rational rectangle-depth sweep counts
the exact best with no phase grid or pose fitter. Match this against the
best straight split with independently translated lattices on either
side, variable cut location, and the same grains. For each side the
number of complete lattice layers changes only at the exact support
heights; all lateral registrations for each layer inventory get the
corresponding exact interval-depth maximum. No phase from a catalogue
of existing packings is used. Finite cases are in boxes shrunk by
0.00002 to allow decimal-safe witness clearance.

Even before that finite sweep, these three **disjoint** collars
certify unavoidable waste in the tested class for widths at least 20
(and modest h <= 2.5):

```
floor(L/T) * T * (h−W)
+ floor(L/dA) * (pA+abs(qA)−1)/2
+ floor(L/dB) * (pB+abs(qB)−1)/2
```

The first collar is the shared periodic seam itself. The top and
bottom wall collars lose at least their grain's world support
`(p+abs(q))/(2d)` minus the same zero-layer excess `1/(2d)`,
per unit wall length. The nearest admissible center layer can only
sit farther in than its support; each complete wall period contributes
this lower bound independent of its horizontal phase. Clipping at the
other walls cannot fill any already absent region. At L=28.4 the
unequal d5/d25 same-sign pair alone costs at least 50.7264957 area
units from these collars, against the matched S13 784-tile waste
budget 22.56. Local seam improvements cannot compensate for the outer
wall losses in this topology.

`audit.json` records the independent exact contact SAT for the
computed minimum of every pair, plain-square verification of finite
material, scoped area caps, and pinned v20/four parser checks for
physical positive controls. Relaxed or theoretical capacity alone
does not count as a feasible layout. This is not an arbitrary
orientation or global packing impossibility.

## Result

An independent direct rational SAT audit found contact but no overlap at
all 15 selected periodic minima. The 123 exact finite crop maxima all
reconstruct as valid wall-safe layouts. Across the 96 large-size profiles,
56 are already below-or-equal to matched S13 capacity by the analytic
collar bound; the other 40 are unresolved by that bound, not certified
solutions. No tested crop beats S13's same-count side or box capacity.

There is nevertheless a real **local construction gain** against the
independently phased straight dissection, not just a better relaxation:

* Unequal d5/d25 opposite sign: 718 actual units at side 28.3700056805
  versus straight-dissection upper capacity 707 at the same box 28.4,
  all four pinned parser routes. S13 capacity in that box is 784.
* Opposite bearings of d5: 831 actual at side 30.37500608475 versus
  straight capacity 808 at box 30.4, all four parser routes. S13 fits
  900 at that box.

The best packing count at both 20.40 and 20.72 is still 19 below the
matched S13 count (and 20 short of a new count). A next design would
need to keep these unequal tilted interfaces short and internal while
preserving a mostly upright outer perimeter; simply widening the
solid tilted halves cannot address the certified collar losses. That
possible redesign is not claimed as a construction here.

## Replay

From the G9 project root (one thread per numerical library). Unpack `coincidence-evidence.tar.gz` into `autoresearch/temp8` for archived paths:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.
d=autoresearch/temp8/dotty_1/ultra_coincidence
M=autoresearch.temp8.dotty_1.ultra_coincidence
python -m "$M.seam" "$d/seams.json"
python -m "$M.finite" "$d"
python -m "$M.audit" "$d"
```

The numeric S13 side table supplied here is checked against its pinned
v20 evaluation SHA; S13 CSV and v20 evaluator are checked unmodified.

Parent independently replayed all three JSONs and both four-route control CSVs byte-for-byte.
