# n83: pay for a sixth diagonal tooth, not a free square

**Stop at 82.** Only owned S13 n82 poses are read. The n83 incumbent
9.63475764863109 is a scalar; target 9.62975764863109. Neither layout
is an improvement over the original n82 (9.535533905932754). No upload.

From Co_Kaggle/g9 with the pinned S13 and v20 files available:

    python -B -Wignore -m autoresearch.temp8.dotty_1.astra63_corner83.run /tmp/replay83
    cmp autoresearch/temp8/dotty_1/astra63_corner83/receipt.json /tmp/replay83/receipt.json

The receipt also pins both CSVs and classes.txt. One CPU thread. Physical
rows use zero-based donor labels in the original order.

## Physical mechanism and bill

The x and y exterior gaps feed opposite ends of the five-diamond rank
#57–61. Open the donor to target width by shifting the high-side upright
banks and centering the intact diamond: held 57 upright + 25 tilted at
9.62975544863109. In the trial, remove the whole outer rank and both
pairs of exterior jambs #13/#3 and #9/#56. The remaining 20 tilted seats
move together by (-.046,+.046). They constitute a 5 by 4, not a 5 by 5.

Use u=(x+y)/sqrt(2), v=(x-y)/sqrt(2). Reseat #13 as a 45-degree tooth
into the low-u pocket against #12; turn #61 to 39 degrees against #56
at high u. Fit the ten intended seats jointly with a signed-face LP, trying
to grow the tenth to a unit. The six actual inclined centers now have:

    label     13      57      58      59      60      61
    u       4.545   5.545   6.545   7.545   8.545   9.595
    v       2.112   1.935   2.067   2.245   2.067   1.984

In particular #59 moved out of the old line and is supported by #8
instead of #63/#64/#65. #58 also picks up #6. All three other jambs
are present. The paid total is 73 retained + six inclined + three upright
= **82**, or 26 major tilts + 56 uprights. The actual side is
9.62975634863109. Both full-count arms pass all 3,321 pairs, walls and
four v20 routes (decimal, Python, pandas default and round trip).

The tenth seat in the vacated shoulder accommodates only a .55363918
trial side in this particular LP. A simultaneous .55363 witness there and
a .62975 witness in the left exterior gap are checked, including the pair
between them; neither is counted. On *each* finished host, the best extra
square anywhere has side in [.62975,.631). The upper bound uses an integer
center/angle cover on a slightly expanded box 9.629757648632. Disk tests
then all four separating axes reject every cell. Angles use intervals
of tan(theta/2) in [-.5,.5]; at interval width d, the central orientation
is within d radians and an inner proxy with side divided by 1+d suffices.
The 24th-order Taylor host axes at scale 1e15 have a 2.5e-12 guard.
Nearest-host lists only select obstructions.

A separate signed-contact floor explains why this specific rank cannot
reach the deeper 9.561 priority just by tightening. Let
t=(1+cos 6°+sin 6°)/2 and h=(1+cos 39°+sin 39°)/2. Keeping the left/bottom
upright stops #12/#42, x13>=4+1/sqrt(2), y13>=1+1/sqrt(2). The four unit
u pitches plus t give u61>=9.58505908. Seat #66 with v66>=1-.046 sqrt(2)
and the selected normal give v61>=v66+t. The #61→56 normal has positive
x,y components, so x56<=W-.5 and y56<=W-3.5 imply

    cos(6°) * (sqrt(2)*(W-2)-u61) + sin(6°) * (3/sqrt(2)-v61) >= h.

Thus W>=9.62299053 for this bearing and support choice. This is not a
claim that all n82 or n83 topologies satisfy that floor.

## Stronger independent nine-for-ten check

Discard all nine roles at once. Let all replacements be unrestricted in
center and angle, without preserving labels, bearings, pitches, either
corner, or the broken rank. Even the other 73 have independent freedoms
relative to normalized n82 in [0,9.63476]^2:

* Each of the 20 remaining diamonds independently adds [0,.10] to each
  coordinate. Each of the 53 upright seats does so on its original high
  coordinates (>5) only. No common phase is assumed.
* In addition, each seat may drift independently ±.01 per coordinate
  and spin ±.6 degrees. A centered proxy of half-side .48 still fits:
  .48(1+pi/300)+.01 sqrt(2)<.5. Both exact arms are explicitly checked
  inside these windows. This family includes intermediate bank openings.

The guarded geometric outer graph covers the whole square in 1/22 cells,
64 angular bins modulo 90 degrees. Center tests first use the unit inradius
and distance to a host proxy. In each bin of half-width a, an inner square
of side 1/(cos a+sin a)-1e-8 is valid throughout. Each candidate-host SAT
projection is enlarged by both the center-cell radius along its normal and
the host's independent shift rectangle. Wall tests use the same angular
proxy. Dropping far tests cannot cause a false rejection.

Edges represent *possible* coexistence. Two actual squares require center
distance at least one. For each cell pair that survives, check both owners'
possible separating axes. For an angle of one owner, grant the smallest
projection cost over all surviving angles of the other, and the most
favorable relative cell displacement along that axis. Displacements and
angles need not agree across different pairs. Pairs with maximum distance
>=sqrt(2) are kept without further testing. Thus every realization induces
a clique (and two units cannot share a center cell).

99,954 center/angle cells survive in 2,404 center cells. Domination of
open neighborhoods reduces the graph to 932, 428, 204, 86, 35, 17, then
nine vertices. More directly, classes.txt is a 9-color partition of the
**original** compatibility graph: columns are floor(22x), floor(22y),
class. Every class is checked edge-free, and each true arm occupies all
nine classes exactly once. A tenth replacement is therefore impossible
in this scoped family. This last test uses guarded floating-point geometry,
not exact arithmetic or a global bound on a differently rebuilt host.

