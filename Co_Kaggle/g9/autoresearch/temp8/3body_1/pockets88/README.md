# The two opposite end pockets cannot share a single vacancy

**At width 9.840, four fixed T4 stairs allow at most 47 additional
units whose bearings are within .005 radians of 45° modulo 90°.**
The centers are arbitrary and each angle may vary independently.
Thus at most 87 total if every extra uses this range. This is an upper
bound, **not** an 87 witness. It says nothing about a farther-tilted
replacement or moving the stairs.

## Exact wider control

T4 is the ten axis-aligned unit cells per corner whose lower-left
indices in local inward wall coordinates are nonnegative integers i,j
with i+j<4. Set r=1/√2. At width W₀=5+7r≈9.9497474683, place a centered
solid 7×7 block at 45°. Its L1 radius 7r fits both walls since 7r<5.
The most inward tips of the four T4s have coordinate sum 5; these
touch the block and the stairs clear each other. Exact integer-pair
arithmetic in the √2 basis checks 89 units, 3,916 pairs and 356 walls.

S13's n88 scalar is 9.882451030481255. The wider control matches
the n89 formula to rounding; it is not a score gain. This is distinct
from the older wall88 control using a 6×6 block at atan(1/2) and
6/4/2 caps. No saved poses, trial, parser or submission.

## Allow actual pockets between the teeth

Use u=r(x+y−W), v=r(x−y). At W=9.840 every allowed unit contains
a concentric (u,v)-aligned square of side d=.995: for any allowed
deviation ε, d(cos ε+|sin ε|)≤.995(1+.005)<1. It is enough to count
these inner squares. The same proof works with .995≤d≤1 and
8≤W<7√2 d; in particular d=1 covers exact 45° at the n88 reference
width. Put A=(W−5)r and t=3r.

For a center (u,v) write U=|u|, V=|v|. Reflections and the interchange
of these coordinates preserve the four banks. Walls require
U+V+d≤Wr. On the positive u side the four teeth have u=A and
v=−t,−r,r,t. A tooth at v=z fills the part of the box with
u≥A+|v−z|: in the inward corner coordinates this is the rectangle
from the corner up to that tooth. Thus:

* If the transverse interval [v−d/2,v+d/2] reaches a tooth coordinate,
  u+d/2≤A. Even equality in transverse position at an endpoint
  suffices: a strict radial excess persists on an interior subinterval.
* For V≤t+d/2 the distance to the nearest tooth is ≤r. Minimizing
  over the transverse interval therefore gives U≤A−d+r. This allows
  protrusion into the open pockets instead of assuming a sealed block.
* Otherwise U<Wr−3d/2−t. In both cases U<5.5d−t<3.5d since Wr<7d,
  .5d<r and 2d<t. The same bound holds for V.

## Count the holes

In each coordinate split (−3.5d,3.5d) into seven length-d bins
centered at id for i=−3,…,3, with shared boundaries consistently
assigned to one side. Each label pair holds at most one center.
In any one label row the horizontal spacings are ≥d because vertical
differences are <d. The analogous statement holds in columns.

In a full row with label +2 the extreme centers span ≥6d, so an
endpoint in an outer column has U≥3d. But A−d/2<3d, and that endpoint
has v between 1.5d and 2.5d. Its interval must miss the tooth at t,
and 2.5d<t+d/2, forcing v≤t−d/2. If all five lower labels of the same
column were occupied, their spacings would imply

    v > −(5.5d−t)+5d = t−d/2.

So a full +2 row requires a vacancy *below it in an outer column*.
A full −2 row requires one above it in an outer column. Transpose
for the ±2 columns.

With no vacancy this already fails. If there is exactly one, it must
be in an outer column since at least one of the ±2 rows is full.
By transposition it must also be in an outer row. But a corner hole
at height +3 cannot serve the full +2 row; likewise −3 cannot serve
−2. This excludes 48 or more inner squares. It neither settles
two-vacancy feasibility nor rules out unrestricted n88.

Replay `sha256sum -c checksums.txt` and
`python3 -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json`.
Without the scalar argument the same geometric checks run independently.
The script verifies the wider control, constants and all 49 possible
one-hole label assignments, not a search over physical placements.
