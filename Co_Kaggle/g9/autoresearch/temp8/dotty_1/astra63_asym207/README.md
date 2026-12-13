# n207 | A paid change of grain inventory

**Result: 206 in both arms.** Switching the end of one grain to make
18+20 changes real contacts, but does not buy the missing upright. The old
bottleneck actually bypasses the transferred unit. No n207 or gain claimed.

From the G9 directory:

    python -B -m autoresearch.temp8.dotty_1.astra63_asym207.run
    python -B -m autoresearch.temp8.dotty_1.astra63_asym207.proof

The second command checks the saved certificate with integer weights,
without invoking a solver. Add `--generate` to regenerate the tree before
checking. The only pose input is n207 in the pinned local S13. Row numbers
here refer to the original zero-based labels, not the compressed 206 IDs.
No external layouts, other-count fitting or score submissions.

## Construction

Nominal working box C=14.875953; material gate W=14.875960371555593.
The S13 reference measures 14.880960371555593. Normalize by its lower
left. Move the axial banks attached to the right/top walls inward by L-C
in the corresponding coordinate and translate the upper oblique grain
by (C-L,C-L). Leave the lower grain in place for this registration.
This does not yet fit.

For the old staircase #4→22→31→39 the outer vector is
(C-12,13-C). At common tilt -a the three support inequalities along
(cos a,-sin a) require

    (C-13) cos(a) + (C-14) sin(a) >= 2.

This fails by 0.007062 at the old 40.75053°. The reflected stair has the
same restriction. Their larger root is 40.01232648°. Use that root minus
0.00001 radian, i.e. 40.01175352°, in **both** arms. This is a necessary
test for these faces, not a global angle bound.

Live roles: all 38 oblique centers and five upright shoulders
#44/104/120/128/201. Center allowance ±0.45 in each coordinate relative
to the register. #59 gets the positive grain's angle in the treatment;
the balanced arm preserves 19+19 inventory. Each receives one 268-pair
signed-separator LP, with the most separated direction at the newly
registered angle for each pair. The objective maximizes the side of
upright #201 with every other tile at unit side, rather than inventing
an empty seat. No square smaller than one is in any CSV. A finite LP
alone would not exclude changing supports: see the separate proof.

| Inventory | #59 center before clearance | Nominal #59 contacts (<1e-7) | Real count |
|---|---|---|---:|
| 19+19 | 6.622790, 7.476097 | #43,51,121 | 168+38=206 |
| 18+20 | 6.686106, 7.526172 | #51,52,121 | 168+38=206 |

The second role is now parallel to #121. Both arm layouts return all
four other shoulders, omit #201 and need <0.091 center movement per
coordinate. Expand only centers by 1.0000002 and add (1e-6,1e-6) before
saving, keeping unit squares. Both 206 witnesses measure
14.875955775190598 and pass 21,115 pairs, walls and all four pinned
parser paths. The original 207 calibration is padded separately and
is not a narrower result.

## Two different exclusions

1. **Mobile posts, upright #201.** The LP reports a possible side
   0.93502041477 in each nominal chart. A 34-pair certificate separately
   proves side 0.93503 impossible with 11 upright anchors fixed and 22
   oblique centers plus #201 each independently mobile by ±0.18 in
   each coordinate at their signed common bearings. This smaller movement
   tube contains both witnesses; the proof does not cover the whole ±0.45
   constructive budget. It uses no walls and no other roles. In particular
   #59 and #121 could both be removed, spun or rehomed; #44/104/120/128
   are also absent. The two paths still reach #52 and #113, which compete
   for space at #201. A new repair has to affect this surviving structure.

   proof.py enumerates all face normals of both squares in every selected
   pair, each in both signs. The Decimal Taylor approximate sine and cosine
   for the stated angle use 30 terms (remainder below 1/59!). In coordinates
   relative to the register, separation reads A d <= b. Multiply by 1e9,
   round to integers and add 20 to each right side; rounding four coefficients
   at movement 0.18 costs at most 0.36 plus 0.5 for the RHS in these units.
   Discard a face only when its relaxed inequality is impossible over the
   independent movement box. The remaining 25 forced pairs and 9 ambiguous
   pairs give a 95-node tree. Each branch covers every remaining direction
   of its chosen pair. For each of 50 leaves, positive integer multipliers y
   on available rows give 100 y b + 18 ||y A||_1 < 0, impossible on the box.
   The smallest normalized contradiction after relaxation is >5.76e-8.
   Solver termination reports do not certify any leaf.

2. **Frozen saved 206, fresh entrant at any center and angle.** The saved
   files both accept an actual separate probe of side 0.9350204 with
   positive SAT clearance. Both reject 0.9351 everywhere. For the upper
   screen, cover all center coordinates by 1/64 cells, prune by wall and
   nearest inscribed disk with outward allowances, then split orientation
   modulo pi/2 into 32 intervals. A trial of side b and angle within h of
   the midpoint contains a midpoint square of side b/(cos h+sin h)-1e-10.
   Reject a cell only if a fixed host square intersects even this smaller
   square throughout the entire center cell, using all four SAT normals
   with favorable center shifts and 1e-9 allowance. Otherwise subdivide
   x, y and angle. Testing only seven nearby hosts is conservative. Zero
   surviving cells at level ten. This separate floating geometric guard
   is not an all-angle theorem for mobile old squares.

The complete release region, side counts, probes, file hashes, full-pair
clearances and v20 records are in receipt.json.

