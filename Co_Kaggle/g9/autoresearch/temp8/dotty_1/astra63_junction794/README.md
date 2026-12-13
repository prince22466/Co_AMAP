# n794: a loaded junction is not necessarily a route to compression

**Park.** No improvement. The budget was one matched, in-place exchange,
not two candidate fits. All reported physical assemblies contain all 794.
There are no donor coordinates, replacement submission or remote operations.

From the temp8 root, with the pinned S13 and v20 files available:

    python -B -Wignore -m autoresearch.temp8.dotty_1.astra63_junction794.run /tmp/replay794
    cmp autoresearch/temp8/dotty_1/astra63_junction794/receipt.json /tmp/replay794/receipt.json

The compact JSON also records pose hashes, pressure checks, dual multipliers,
local alternatives and parser outcomes. One CPU thread. Widths below are
verified local sides, not scores:

* Unchanged S13 decimal n794: 28.681107141180640; target 28.676107141180640.
  The original strings pass v20 directly, via Python repr and pandas
  round-trip; the **default pandas parse/save fails certified overlap**.
  The source is not overwritten or silently hardened. raw_sha covers the
  original x,y,angle columns in donor order plus their header and LF endings.
* Guard only, same bearings modulo a quarter turn, 1.0000001 spacing:
  28.68110990929135, all four routes pass.
* #250 converted to an axial seat: 28.74190029273962, all four routes pass.
* Matched #179: 28.971228685916387, all four routes pass.

The latter two are paid-opening controls, not contenders. Every physical
assembly is checked against all 314,821 pairs and wall extents, then the
pinned evaluator on all four serializations. Indexing is zero based.

## Why #250, why not run a whole fit?

Among 2,330 pairs with signed separating-axis (SAT) gap below 1e-6,
2,149 differ by <.1 degree and 51 by >5 degrees modulo 90. Both #154 and
#250 have five contacts, all >5 degrees. A raw dual vector from a single
degenerate support LP can price one of them at zero arbitrarily. Instead,
for selection only, take the best nominal separating face per pair within
.012, require an additional .0001 gap simultaneously on a junction's five
tight contacts, and measure increase in minimum signed-support side divided
by .0001. This is a pressure diagnostic, not a feasible layout or a proof.
#250 costs 1.56584 vs #154 at .97653. The largest #250 prices are carried by
#249 (.675), #296 (.617), #290 (.274). Only #250 is selected. #179 is an
ordinary degree-five junction, all angle differences under 1.44 degrees.
The #250/#179 center-to-wall distances are 8.107/8.195 and both have
7/26/46 centers (including self) at radii 1.5/3/4. #179 price is .34626.

**Pre-fit veto.** Delete the union of both nine-role patches in an outer
bound only. Even these remaining 776 seats, each movable independently,
force the following guarded floors:

    per x,y movement   independent bearing drift   side lower bound
    ±.030              ±.003 degrees               28.67664140
    ±.020              ±.007 degrees               28.67672034

Motion is measured in the common lower-left normalized box. No constraint
from the removed 18 is used. Thus no local rewrite in these tubes could meet
material, even if all 18 could be inserted freely. This is a scoped
calculation, not an unrestricted bound or a claim that small gains are
excluded for arbitrary new roles. No general packing fit was started.

Here is the alternate-face handling in lock(). A unit with bearing drift
bounded by a radians contains the centered nominal square of side 1-a. For
each original candidate normal e directed toward the second center, the
proxy separation gap is at most g_e + 1.208 a, where g_e is the original
gap on that normal. With independent coordinate freedom r, a possible
separator must have g_e + 1.208 a + 2r||e||_1 >= 0. Opposite signed axes
cannot separate because 2r sqrt(2) < 1-a. If the best original normal is f,
a necessary relaxed inequality is

    f · (move_i - move_j)
       <= max_possible_e [ g_e + 1.208 a + 2r||e-f||_1 ].

This does not freeze ambiguous corner contacts. Dropping more distant
pairs and weakening wall projections only relaxes the test. For Mz <= b,
any nonnegative y bounds the side change c·z from below by
-y·b - sum_j |c+M^T y|_j R_j, with coordinate bounds R_j=r and side
change bounded by one (it suffices to exclude a box at the target). The LP
only supplies multipliers. lock() recomputes this last scalar in integer
arithmetic after rounding coefficients and nonnegative weights at 1e12,
inflating RHS by another 1e-10 for coefficient rounding. Geometric data and
normals are computed in floating point with outward slack; these are
numerical certificates, not formal interval proofs of the transcendentals.

## One discrete exchange and its matched opening

Turn #250 clockwise by 9.3419592965 degrees to match #290 and #296. Raise
that now axial unit into their bank and translate two connected strips,
[249,248,247,246] and [241,240,239,238]. For #179 apply exactly the same
turn, not a smaller change chosen to suit its surroundings, using
[178,177,176,175] and [170,169,168,167]. Adjacent members are touching;
each strip spans <1.63 degrees in bearing. Each arm gets the junction and
two independently translating intact strips (six scalars, ±.125 each).
Other centers follow one prescribed radial opening, displacement
s d/(.36+|d|²)^.4 for offset d from the junction. This concentrates
separation near the exchange rather than spacing out the whole board
uniformly. Each arm uses the same range -.01 <= s <= .125. The forward
paid witness uses s>=0 and includes only the small common packing guard.
The seven-variable LP selects one signed separating face per local pair;
the positive witness, not its objective or solver status, is the evidence.

#250 advances .08836 in y as hoped. But the new axial seat now competes
with #258 and #241. The top #296 limits the motion that could clear #258;
#241 must absorb the resulting sideways displacement. Its linked foot
#238 is wedged by #229 and #237. This five-link obstruction survives
alternate faces. The #179 control is stopped directly by #171 and #187.

For each declared obstruction, death() enumerates all possible signed
face choices (discard only via interval bounds; merge numerical duplicates
within 1e-10 with 1e-9 RHS slack). It rejects a branch of Mz<=b only with a
nonnegative weighted sum whose minimum over the variable box exceeds its
weighted RHS, including the actual residual. All weights and residual-
adjusted margins are archived. Results:

* Allow every center an additional independent ±.002 xy and every bearing
  ±.1 degree, including the junction and the strips after their coherent
  motion. The proxy half-side .49625 is safe since
  .49625(1+pi/1800)+.002 sqrt(2) < .5. The corresponding support erosion
  is at most .00375(1+sqrt(2)) per pair. All branches fail for s up to
  .0025. Above that value, the original x-extremes #40/#332 alone require
  side >28.68319 in either arm: opening slope >3.134, two x jitters cost
  .004, and each square's half-width changes by at most half the angular
  drift in radians. So even a nonmaterial improvement is excluded here.
* With no extra jitter, add #295 against #250 to the obstruction; the
  control adds three contacts down its neighboring strip. The larger
  tests give s>.018170 and s>.087400 respectively, while the actual
  fully legal openings cost .01817230 and .08740242 (rounded up). These
  are brackets on opening amplitude, not box-side lower bounds.

The two screens answer different questions. The first leaves all 18 patch
roles out of the equations and allows all other seats to vary independently
inside their tubes. The second specifically covers the paid turn and
coherent strip mechanism, with a different surrounding-motion allowance.
Neither justifies more local optimization of these same seats.

