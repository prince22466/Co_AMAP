# Two-end reassignment at n295: not enough seats in these bands

**Result:** a legal 294 at 12+8/√2, a legal shifted 293 at 17.679,
and at most 294 after the specified coupled exchange. The latter is
an upper bound, not a 294 witness at that registration. The n295
scalar 17.698042929357342 would give .00110872 direct savings at
17.679 **only if 295 fit**. No incumbent poses, search, or submission.

Let d=1/√2. T(r) denotes upright cells at integer inward offsets
i,j≥0, i+j<r from a corner. In order SW, SE, NE, NW take ranks
6,11,6,11. Center a 15×8 diagonal plate at the box center, with
axes (d,d) and (−d,d). In side 12+8d the bank support tests are
7+15d ≤ W and 12+8d ≤ W; all 174+120 fit.

Now W=17.679. Raise the plate one unit and use ranks 7,12,5,10.
There are 176+120 nominally. Bottom banks overlap on three pairs;
drop the last two SW cells in the bottom row. The plate's uppermost
tooth protrudes by h=1+(23d−W)/2; remove just it. This leaves 293.
The checker tests every wall and every pair exactly, including all
omissions. Its D labels give twice the longitudinal and transverse
plate indices relative to center.

## Coupled exchange

Remove the whole remaining bottom row (17) and the two plate teeth
adjacent to the missing top tooth. Keep the other 274 unchanged.
Restore 21 with arbitrary bearings and any split of **centers** between
y≤1 and z=W−y≤3d−h, the depth of the three closest retained plate
centers at the top. Tiles may straddle these cuts. We use only their
radius-1/2 incircles, so any two centers must be at distance ≥1.

* **Bottom.** At y=1 the retained second row leaves only the .679
  gap between x=6 and 6.679. At least one of the gap corners or
  the rest of that row lies horizontally within .3395 of each
  center. Thus .5≤y≤1−√(.25−.3395²)<.633. Consecutive x positions
  differ by >.991, so 18 need >16.847 against 16.679 available.
* **Top.** Since 3d−h<2, the first two upright rows force
  9.5≤x≤W−4.5=13.179 (even narrower in the first row). At depth
  3d−h the retained plate centers have x coordinates x₀ and x₀±2d
  with x₀=(W+7d)/2. The interval above is within [x₀−3d,x₀+3d],
  hence some horizontal offset is ≤d. Vertical separation is ≥d,
  giving .5≤z≤2d−h<1.122. The first upright row occupies x≤10
  and x≥W−5 for 0≤z≤1. Clearing this row by .5 requires horizontal
  inset >√(.25−.122²)>.484 from each end of the gap. That leaves
  span <1.711; each successive x separation is >.782. Four cannot fit.

Thus at most 17+3 return, not 21. Other center bands or a different
retained set are not covered. No general n295 bound follows.

Replay with standard Python 3 and assertions enabled:

    sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json
