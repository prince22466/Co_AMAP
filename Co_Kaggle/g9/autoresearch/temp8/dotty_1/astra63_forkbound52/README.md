# n50 → n52: same-handed versus opposite-handed fork

The two new hands each attain **50**, and neither permits a 51st unit
with the 44 retained roles inside the motion bounds below. Even removing
all four hinge seats at once does not permit 52 with the looser 40-role
registration. This does not cover an arbitrary redesign of both banks.
No claim of a narrower 52 or score change.

Replay from Co_Kaggle/g9 with Python, pandas and g++ (C++17):

    python -B autoresearch/temp8/dotty_1/astra63_forkbound52/replay.py /tmp/check52.json
    cmp /tmp/check52.json autoresearch/temp8/dotty_1/astra63_forkbound52/proof.json

The receipt pins the S13 source, local v20 readers and two paired n50
fixtures. Only n50 poses are used. Target width 7.7021067811865532.
All upper tests use [0,7.707108]², outward of both target and incumbent.

## Architecture and actual count

Let C=7.702101 and h=53/14. For each S13 n50 signed coordinate x, place
corner uprights at x+h when negative and x+C−h when positive; similarly
for y. Omit #16,#43 and all obliques. This leaves 6,10,6,10 upright
corner seats. For lower roles #17…22 add h to each raw coordinate and
retain the nominal positive angle near atan(3/4). Use their six partners
#44…49 as follows for the reference registration:

* Same: (x,y,t) maps to (C−x,C−y,t).
* Opposite: (x,y,t) maps to (C−y,C−x,−t).

The second is a physical reflection, not a relabeling of orientation.
Every held role may move independently by its listed radius per x, y,
and modulo-π/2 bearing. Replacements can move anywhere, at every
bearing, with no identity, bank, incidence or relative-order conditions.

| Chart | Released labels in addition to #16,#43,#23…26 | Held | ±xy | ±rad | New required for 52 | Free cap | Total cap |
|---|---|---:|---:|---:|---:|---:|---:|
| six | none | 44 | .070 | .020 | 8 | 6 | 50 |
| ten | #21,#22,#48,#49 | 40 | .008 | .008 | 12 | 10 | 50 |
| wide | #21,#22,#48,#49 | 40 | .040 | .020 | 12 | 11 | 51 |

Both hands have these same upper bounds. The four hinge labels are
completely removed from the last two tests, not merely given extra
play. To reach 52 even after replacing all hinges, at least one of the
other 40 roles must depart the wide tube, allowing all reassignments.
The narrower ten chart and the six chart are not nested. The wide cap
of 51 is not evidence that 51 can be built.

### Verified fixtures

The paired astra63_fork52 controls both pass 1,225 raw hard separating-axis
tests, wall checks, and four v20 readers (literal decimal, Python float
repr, pandas default and pandas round trip). Both have width
7.702102340420199 and minimum raw gap ≥.0000001999999985. Both are truly
paid 50-unit layouts:

* Same: 32 axial + 12 tilted held, then 2 axial and 4 tilted returns.
* Opposite: 32 axial + 12 tilted held, then 3 axial and 3 tilted returns.

The extra upright buys no net seat. The replay uniquely matches each
held role in the six chart, allowing angular periodicity. Maximum errors
are under .063559 in xy and .004797 rad on 44 roles. The 40-role subset
has maximum xy error .018472 or less (still above .008), so the fixtures
certify attainment in the six chart and a lower bound in wide, but do
not establish attainment in the narrower ten chart.

## Continuous exclusion, not a sampled angle menu

The code divides the full center domain in each hand into closed
.055 (six), .050 (ten) or .080 (wide) fine squares clipped at the border, grouped 8×8. A group has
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
free/free projection loss is <2×6.708×.51+1 <9 microunits, including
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
at most twelve class bits and no approximate optimizer. At full selections,
retry disk and SAT checks on coordinate hulls and unions of surviving
bins, then split a cell mask into two nonempty subsets and try both.
Single-cell leaves may undergo coordinate bisection. A surviving tuple
at .0004 or any budget hit fails the proof.

Across the six full-box tests there were 8,304 fine cells after unary
pruning, 7,807 complete group sets, 257,043 exact mask checks, and
**zero unresolved**. No coordinate bisection was needed after mask
bisection in the final checks.

