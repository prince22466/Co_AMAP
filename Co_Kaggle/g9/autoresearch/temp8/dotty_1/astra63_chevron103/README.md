# n103 final folded-seed checkpoint: two opposed chevrons

**Stop at 102.** One deterministic geometry change, matched unchanged
roles, no random sweep or free fitting. Both saved 102s pass all four
pinned parser routes at 10.6742299. No 103rd unit or score offer.
A stronger two-case argument below removes the old assumption of fixed
40-seat positions and exact 45° newcomer bearings. It is not a general
lower bound on n103.

## Actual geometry

Set W=10.6742320. Reconstruct the verified fold locally, changing no
roles for the matched arm. Use the same centered frame
u=(x+y−W)/√2, v=(y−x)/√2. In the new arm, the two full outer layers
move to u=±3.5055, v=1.011j for j from −3 to 3. Turn alternating
bearings by +.5°, −.5° about 45°. At the four supporting tip posts
on each of the corresponding banks, counter-turn by ±.08° and shift
each center coordinate inward by (cos t+sin t−1)/2+1e−6, t=.08°.
The other 80 poses are unchanged. All 22 changed roles are disjoint
from the entire prior 18-role paired-pocket release.

Interpolate all changed centers and angles linearly in a parameter
s from zero to one. The computer checks all 5,151 pairs on 128 time
intervals. Each pair uses a common signed separating face **index**
at the two ends of each interval. For either such face, the projected
center separation minus support is a minimum of four smooth functions,
by expanding the absolute sine/cosine support as a maximum over signs.
Every smooth function has absolute second derivative below .003:
each center speed <.034, each angular speed <.009 radians per unit s,
pair distance <16, so the bound is

    2(.068)(.009) + 16(.009)^2 + (√2/2)(.018)^2 < .003.

The wall supports have smaller curvature. The secant error is at most
.003/(8·128²), plus a 1e−10 numerical guard. Minimum guarded separation
through the path exceeds 7.70e−8; all wall margins remain positive.
Thus this is a hard, connected 102-unit path, not a 103-unit path.

## Why this motion cannot admit a newcomer of any orientation

The 512² closed rectangles covering every possible center in
[.5,W−.5]² each have a named starting incumbent within .87823067
of every point. A KD-tree suggests a blocker, then integer upper
distances include coordinate rounding and full rectangle extent.
The entire motion changes each center by <.034. Even an additional
independent displacement of .08 per incumbent would leave the
chosen blocker less than 1 from an entrant, forcing the inscribed
radius-.5 disks to overlap. This check is independent of every bearing.

## Stronger mobile-support bound, no layer or contact assumptions

In a box of width W take 40 nominal seats: one flush 4,3,2,1
triangular corner bank in each corner. Each may move independently
by .002 per coordinate and rotate by .10°. Allow another **63** unit
squares at arbitrary positions, each within 1° of diagonal. Both
physical arms and the connecting path have the corresponding 62.

Each extra contains a square at 45° of side z=.9828 since
z(1+π/180)<1. Its L1 radius is r=z/√2. Every point of an ideal
bank has a corresponding moved point at L1 distance below
e=.006, using .004+π/1800<e.

In the southwest, every refill center must have x+y≥4+2(r−e).
Otherwise take i=floor(x−r+e), j=floor(y−r+e); walls give
i,j≥0, and i+j≤3. The nominal cell (i,j) is occupied. If the
center lies in either coordinate interval its L1 distance to this
cell is <r−e. If beyond both upper ends and i+j=3 the distance is
<2(r−e)−1<r−e. If i+j≤2 use occupied cell (i+1,j) instead.
Thus the moved material would intersect the inner square.
All four corners, followed by the box walls, yield

    |u|,|v| ≤ A=(W−4+2e)/√2−z,   |u|+|v| ≤ B=W/√2−z.

Cut each coordinate into eight equal bins of length A/4<z.
Each cell holds at most one center. In a row, any two have
u separation at least z; in a column the analogous v bound holds.
With 63 centers, precisely one cell is empty. A 64th could be
discarded first. Use zero-based indices (column,row).

1. If the empty cell is not a corner, either both extreme rows
   or both extreme columns are full. Suppose the former; by
   reflection choose column 0 full. Its two extreme centers have
   u≤A−7z, hence |v|≤A+B−7z. Their v spacing is ≥7z, forcing
   **21z≤2(A+B)**.
2. Otherwise reflect so the missing cell is (7,7). Full row and
   column 0 give u00,v00≤A−7z. The clipped wall then gives
   u00,v00≥7z−A−B. Therefore v07≥14z−A−B and
   u07≥v07−B≥14z−A−2B. The seven occupied cells in row 7
   give u67≥20z−A−2B. Symmetrically v76≥20z−A−2B.
   Since u76≥u67 and v67≥v76 by bin order, *both* coordinate
   separations between (6,7) and (7,6) are ≤2(A+B)−20z.
   To avoid overlap one must be at least z, again forcing
   **21z≤2(A+B)**.

The new contradiction margin 21z−2(A+B) is >.01858 at the target
and >.00444 at the incumbent upper rounding 10.679232047362.
Equivalently the width must be at least 2−e+25z√2/4, conservatively
**10.6808033525**. The argument allows every refill to move freely;
it does require the 40 bank roles and the stated angle tolerances.
An exploratory relaxation eliminating all role and angle restrictions
on the 22 changed squares was inconclusive and is not used as a bound.

## Replay

From `Co_Kaggle/g9`, one CPU thread:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    D=autoresearch/temp8/dotty_1/astra63_chevron103
    python -m autoresearch.temp8.dotty_1.astra63_chevron103.check "$D"

No target poses, outside coordinates, upload, or board publication.


## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xJf autoresearch/temp8/dotty_1/check_1213/n103-chevron-pair-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `e802c9fac2c1524607e2202f0a97400323bf71c1600458d7397a4b072d3b2623`.
