# n131 → n132: an opposite-grain junction

**No 132.** The coupled construction physically returns 131 at
11.971044194208398. The best joined independent-lane construction returns
130. The donor already had 131 at 11.949659588035882, so this is not a
packing gain. Only owned n131 rows are used, not n132 coordinates.

From the G9 directory:

    python -B -m autoresearch.temp8.dotty_1.astra63_junction132.run
    python -B -m autoresearch.temp8.dotty_1.astra63_junction132.run --verify

The first command recreates the witnesses, four-route checks, receipt and
36 directional bounds. The second checks the saved bound weights and
reconstructs the spatial exclusion without optimizing.

## How the bridge works

Use zero-based source labels, normalize the bounding box to the origin and
set C=11.971042. Increase x when x>7.01 and y when y>4.99 by C minus the
donor width. This leaves 131 legal, but opens several gaps. Hold 122;
release the positive arm [112,113,114,57,130] and the negative arm with
upright shoulders [33,36,107,98]. Give each center ±.30 on each axis.

The gap between #33 and #36 is especially close to switching supports:
along their own first normals the gaps were -.00307190 and 0, respectively.
Turn #57,33,36 to +28.5°, −30°, −19° and put #33's first normal in
charge instead, driving #36's former separating projection at least
.002 inside overlap. With these bearings and the new normal, close a loop
of simultaneous physical contacts:

    114 → 57 → 33 → 36 → 107 → 114

The winning nominal realization has those five zero gaps and the two
#33/#36 projections at 0 and −.002. Other pairs select one positive-side
normal at the changed bearings. This is a fixed signed-support experiment,
not a claim that other supports are impossible.

**Match.** Both arms use the same release, angular changes, support transfer
and one linear solve per registration, 21 each. The three registrations
are circumcenters of the original opened loop's three triangles. At each,
allow ±.35 coordinate motion for a companion square at seven bearings
(0, the shallow shoulder, the main positive bearing, all three changed
bearings, and 45 degrees). The LP picks a compatible side in [0,1] along
the selected supports for this probe. Only unit sides count. In the coupled
arm the two crossings must both touch and all constraints hold together.
In the control each lane sees the same held exterior but neither sees the
other's live seats. Omit only the cross constraints, use two independent
probe copies and maximize the sum, a single block-diagonal solve. At join,
test all pairs, counting any full-size proposed unit, and pay the smallest
number of removals among clashing squares; no rescue fit.

- The coupled arm returns all nine released squares. Its best registered
  probe has side .48123037 at (7.25370,5.19681), far short of a full unit.
- The independent arm's best join deletes #107 due to clashes with #113
  and #114. Nine apparent full companions on the first lane each clash with
  both #36 and #98 on return. The first example has 128 hard before the
  second lane, but after joining, at least three out of 132 must go. The
  stored hard salvage deletes #33,107 and the proposed #131, leaving 129.

The six CSV controls contain only unit squares. Scale centers (not squares)
by 1.0000002 and add 1e-6 to both coordinates to preserve positive clearance.
All pairs, walls and four pinned v20 parse paths are checked. The donor and
opened donor are both stored as separate padded controls. Saved CSV rows
are renumbered; release and collision labels in the receipt stay original.

## Exclusion of an arbitrary new unit

Keep the changed bearings, one signed support per old pair, and center
motion bounds. Drop all five touch equalities and the requirement that
the #36 normal be lost. For this relaxed region A d <= b, save a nonnegative
dual weight vector for each of the 36 signed coordinate extrema. Round
A,b at scale 1e9 with 20 nanounits of outward slack (at most four rounded
coefficients active per row and |d|<=.30). Regardless of optimality, each
weighted sum gives the bound

    e d <= y b + .30 * ||e - y A||_1 .

Compute the right side with integer products, then round the center
enclosures outward. The widest coordinate interval is .058883 or less on
#36. Cover [.5,11.5]^2, which contains every possible center of an extra
unit at W=11.97104838, by 220×220 cells of side .05. For each cell choose
one nearby old unit and bound distance throughout the entire cell against
the entire enclosure using an integer far-corner check. The largest such
bound is .909193. Distinct unit squares at any bearings require center
distance at least 1 by the inscribed disks. Thus even a further .09 Euclidean
motion per old center and arbitrary turns about those centers cannot open
an extra full seat in this chart. This last result is independent of the
seven probe bearings, not a universal bound on other n132 topologies.

