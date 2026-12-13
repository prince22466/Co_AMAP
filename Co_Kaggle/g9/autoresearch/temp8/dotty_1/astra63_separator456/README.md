# n456: a free bearing is not a deleted square

**Stop before fitting.** All 16 one-per-pair choices, including the first
(440,149,434,165), and the (440,445,135,149) noncoverage control are
excluded at both requested thresholds. The original, unchanged n456 passes
the pinned v20 decimal route at 21.84666719284380124697...; the code checks
all 103,740 original pairs and accepts its separator geometry. No new
layout, score, or upload. Labels are zero-based in the pinned n456 group.

In Co_Kaggle/g9, run single-threaded:

    python -B -Wignore -m autoresearch.temp8.dotty_1.astra63_separator456.run /tmp/replay456
    python -B -Wignore -m autoresearch.temp8.dotty_1.astra63_separator456.opposite /tmp/replay456
    for f in receipt opposite; do
        cmp autoresearch/temp8/dotty_1/astra63_separator456/$f.json /tmp/replay456/$f.json || exit 1
    done

## Scope and consequence

Every center is independently mobile ±.05 in x and y about S13 after
centering each enclosing box at the origin. All unit sides remain one.
Only the chosen four bearings are free, without angular restriction.
No separator or contact graph is held. The deletion report motivates
the chosen labels; no deletion scores or outside poses enter this test.

Use the following two outer and two inner chains, expressed as
P -> X -> Y -> Q. The opposite corner is turned 180° for the analysis.

    outer 0: 435   440   445   454
    outer 1: 120   135   149   152
    inner 0: 431   434   441   442
    inner 1: 136   165   151   169

Both outer paths independently reject any choice freeing at most one
member of that outer pair. Both inner paths independently reject keeping
their inner pair fixed, even with arbitrary outer bearings. These are
necessary subproblems: excluded paths do not rely on the other unconstrained
tiles taking any favorable pose together. All 70 four-of-eight choices
therefore fail by inclusion, not 70 new solves. Any viable subset of
these eight in this chart would need to free **both** outer pairs AND at
least one member of **each** inner pair, i.e. at least six bearings.
No six-role feasibility follows. Larger center changes or changes of
bearings outside the eight are not covered. The result is not a global
bound, and does not exclude gains smaller than the finest width gap.

## Tests and units

All tested sides were rounded *up* at scale K=100000000000. The last
stress check is below the original by just under 1e-7. The outer entries
count a disjoint cover of tangent-half-angle intervals (endpoints shared),
not optimizer iterations. Matched bounds are in ordinary side units.

    width            outer leaves 440,445,135,149   inner U   V0        V1
    21.84166719285             21 17 20 17          .993042   .983329   .987354
    21.84566719285             33 21 33 21          .998608   .990854   .994878
    21.84666709285            114 65 111 64          .99999989 .992735   .996760

For a rejection the actual integer/rational comparisons, not the table,
must exclude both projected center gaps against the proxy requirement
.999999999. Both matched controls at the original width instead allow a
U gap 1.0000000294. No optimizer or floating LP status is used.

## Geometry of the posts

The outer P is constrained by a 19-upright run from the left wall and
two uprights from below. Q uses one upright from the right and 19 from
above. The corresponding inner counts are (18,3) and (2,18).
The code records all labels and checks order and transverse overlap
throughout the coordinate windows. Each upright contains an exactly
axis-aligned square of side s=.999999999. Thus adjacent ranks must retain
their order and at least s center pitch. For instance P_x >= 18.5s-W/2
on an outer chain. The posts are still movable inside those inequalities;
they are not fixed at their old coordinates.

A common rational frame U=(c,sin theta), V=(sin theta,-c), where
c=cos theta and theta is approximately 34.73490026 degrees, supplies
inner squares of the same side s for every fixed tilted role used.
The rational normals are constructed by the tangent-half-angle formula.
The check uses degree-34 rational Taylor sums of the *source decimal*
angles, with remainder below 1e-22 on |angle|<=1.6 and wider comparison
guards. It verifies both the inscribed proxies and the centered box
rounding. The movement allowance is enlarged by two quanta of 1/K.
All subsequent separator clipping uses integer or rational arithmetic.

## Free angle on an outer pair

Let t=tan(angle/2). The interval [-.5,.5] covers all orientations modulo
90°. In a subinterval of length d the center angle differs by at most
d radians from every allowed angle. Its aligned inner square of side
1/(1+d), rounded down, is valid throughout since cos(phi)+|sin(phi)|
is at most 1+|phi|. This proxy is only a conservative rejection test;
it never counts as a physical replacement.

For each of the three contacts, enumerate the eight signed normals from
both squares' axes. Separation requires at least one signed projection
to clear the sum of the two half-projections. Round required projection
down. For P -> X, give P the most favorable allowed location independently
for each possible normal. Clip the X center box by each of the resulting
closed half-planes and retain the union of vertices in homogeneous
coordinates. Similarly clip Y against Q. For X -> Y, the maximum
difference along each candidate normal is the sum of two independent
support maxima on these two unions. Each maximum is rounded up. If all
fail, the whole interval is excluded, even before testing other contacts.
Otherwise bisect. The receipt gives exact integer interval endpoints
in units of 1/2^35 and the obstruction (1 left, 2 right, 3 middle).
Every leaf in these runs was excluded by the middle separator. The
positive original-orientation check prevents treating an old contact
as generally impossible.

## Noncoverage: why switching to the transverse face also fails

When the inner pair is fixed the X -> Y separation must pay s along
U or V; the signs are forced by the drift boxes. P -> X and Y -> Q
have only a U separator each (verified against every signed alternative).
The resulting U ceiling is insufficient. V looks much more promising
if each square is considered in isolation. It is not.

For inner 0, the 20-upright bottom run ending in #439 fixes lower bounds
on both its coordinates. #439 -> #444 -> #451 must use U both times.
Thus U_451 is bounded below. The right wall bounds x_451 above. Since
V_451=(x_451-c U_451)/sin(theta), this gives an upper bound on V_451.
From #441 to #445 to #451 the absolute U differences are below .391175
even at full movement, strictly less than s/2. For each of these two
steps the arbitrary #445 contains its central disk of diameter s. Its
center projects into the open tangent span of the fixed neighbor's
face, so disjoint interiors require a V center gap of at least s.
Both V signs are positive, hence V_441 <= V_451 - 2s. Subtract the
minimum V_434 allowed by the center box. The remaining V gap is below s.

opposite.py checks the same matched control on the other side, not a
new treatment. In the 180° frame the run ends at #406, followed by
#386 -> #134. The analogous disk steps are #151 -> #149 -> #134.
The opposite coordinates are measured from their actual source rows,
not copied by assuming reflection symmetry. That transverse avenue is
also too short.

