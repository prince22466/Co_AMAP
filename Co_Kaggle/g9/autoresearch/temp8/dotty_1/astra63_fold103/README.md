# n103: re-register the two wall-clipped edges of an eight-layer grain

**Gate not passed.** The matched construction grows 100 to 102 actual
units. A tighter 102 checks at 10.6568579, not better than S13's
10.60582869643. The new architecture has no demonstrated 103rd entry,
and its two largest mixed pockets are jointly closed under the tested
recut. No optimizer, submission or incumbent change.

## Why this count

S13 n103 is 10.679232047361314. At the requested 10.67423204736, a
real 103 would save 0.00049266463921 on that local v20 term. The first
integer frame would be 124 at 11.67423204736, already .0173778 worse
than its incumbent. No inferred cascade is counted. The larger n104
width 10.70710678 does not fit. Instead of grafting its thin line or
retaining n102's tilt layout, start with 40 upright seats plus enough
interior mass for 64 tilted units. One net loss is affordable.

## Measured construction

Four 4,3,2,1 triangular banks of upright units occupy the corners. In
a centered orthogonal frame at 45°, write u=(x+y−W)/√2, v=(y−x)/√2.
An 8×8 candidate array at half-integer coordinates would exceed the
walls at four extreme corners. The physical control removes them:
6+6×8+6=60 tilted, hence 100 units. In the new construction retain all
six interior layers and all upright seats. At each u=±3.5 change
the *entire* edge phase from the surviving half-integers −2.5…2.5 to
integers −3…3. This seals both edge joints: adjacent u separations
alone suffice everywhere, with independent wall checks. Use pitch
1.0000001 and inset 1e−6. There are now 62 tilted and 40 upright units.

| Actual control | Count | Four-parser maximum width |
|---|---:|---:|
| Clipped | 100 | 10.67422994736 |
| Folded | 102 | 10.67422994736 |
| Folded, tightened analytically | 102 | 10.65685790000 |

All three clear positive wall and full SAT checks. The tight nominal
width is just above 5+4√2 from the four corner supports. The placement
generator reads no inherited coordinates; the nearby scalar results
are used only to measure leverage.

## Why another freely positioned diagonal unit cannot work

The following argument is not limited to the constructed slats. Keep
the 40 corner seats. Suppose 63 further units all have bearings within
.04° of 45° modulo 90°, but unrestricted centers. Each includes a
45° inner square of side z=.99930, since
z(cos(.04°)+sin(.04°))<1. Use z=1 for exact 45°. Write r=z/√2,
the L1 radius of an inner square.

For the southwest nominal bank, the forbidden corner region includes
all centers with x+y<4+2(r−e), e=.000004. In fact x,y≥r by the walls.
Put i=floor(x−r+e), j=floor(y−r+e), so i+j≤3. The cell (i,j) is
occupied. If either coordinate lies in its corresponding unit interval,
the L1 distance to this cell is <r−e. If both exceed the upper ends
and i+j=3, the distance is <2(r−e)−1<r−e. For i+j<3 the adjacent
cell (i+1,j) is occupied and covers x, giving the same strict bound.
Moving a nominal bank seat to its physical, padded center costs <e
in L1. Thus this inner square would intersect the bank internally.

The other three corners and the box walls now give

    |u|,|v| ≤ A = (W−4+2e)/√2 − z,
    |u|+|v| ≤ B = W/√2 − z.

Split each coordinate range into eight equal bins, each shorter than
z. No two inner squares can be in one of the 64 cells. With 63 units
at most one cell is empty. Choose an extreme u column and an extreme v
row that are both full, avoiding that one missing cell. Their shared
corner unit is at one end of two eight-unit sequences. Within the row,
successive u coordinates must differ by at least z; the analogous
statement holds for v in the column. Hence both |u| and |v| there are
at least 7z−A. The necessary inequality 14z−2A≤B fails:
the guarded contradiction margin is >.01337 for z=1 and >.00147 for
z=.99930. With exact 45° the resulting width threshold exceeds
10.680535 even with the packing inset. This is above n103's incumbent.
This argument alone does not exclude wider angle mixtures.

## Direct entrant and two-pocket test at the target width

On the entire possible center square [.5,W−.5]² the nearest incumbent
center is always within .873961, using a 1,025² mesh with the maximum
half-diagonal added by the 1-Lipschitz distance bound. An entrant needs
distance ≥1 by inscribed disks. Thus no newcomer fits even if all units
rotate and each center can move .126. This does not assert a global
maximum free square side.

The most distant sampled point, up to half-turn, is (2.36116,8.31308).
Use its nine closest roles, including the final tie, and their nine
opposites as one joint cut. This removes **six upright and twelve tilted**
units; 84 stay fixed. All newly placed units are free to choose any
position and angle anywhere in the entire box. There is no assignment
to an old slot or row.

Cover positions by cells of side 1/32, guard the disk check by the cell
circumradius, and cover orientations by 64 intervals modulo 90°. The
midpoint inner square of side 1/(cos δ+sin δ)−1e−8 with δ=π/256 is
contained for all angles in its interval. The reusable cover/joint
functions from astra63_notches146 take this host and these cells
explicitly. They relax each separating projection by its full center
uncertainty and admit the most favorable surviving relative support.
Thus any physical pair needs an edge, although an edge need not be
realizable. This is an outward-guarded floating calculation, not
directed interval arithmetic.

Of 9,938 center cells passing the disk test, 9,796 retain at least
one possible angle interval. Partition by midpoint x below/above W/2,
ignoring cross-side constraints for an upper. Collapse open-neighborhood
subsets and color each remaining 13-vertex graph. The lifted assignment
is checked directly on the original full graph: **nine edge-free
classes on each side**. At most one entrant can occupy each class.
This proves the conditional count upper 84+9+9=102; restoring the 18
removed units attains it. labels.json stores (i*512+j)*32+label.
A subsequent idea must change other material, not fit these two
openings or turn this result into a score claim.

## Replay

From `Co_Kaggle/g9`:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    D=autoresearch/temp8/dotty_1/astra63_fold103
    python -m autoresearch.temp8.dotty_1.astra63_fold103.geometry "$D"
    python -m autoresearch.temp8.dotty_1.astra63_fold103.recut "$D"


## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xJf autoresearch/temp8/dotty_1/check_1143/n103-fold-rail-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `d88b9a11948c82c25b9cda6ea3a19f50dcb01ff125b6a05458e6429ffb0033db`. Full physical endpoints and proof trees included.
