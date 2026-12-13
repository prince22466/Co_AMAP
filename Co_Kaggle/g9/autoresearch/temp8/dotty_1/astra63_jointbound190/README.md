# n190: pay for the surrounding owners, not only the cheap tiles

**Necessary condition; not a packing or score improvement.** In any legal
packing of 190 unit squares in a square of side strictly less than 14,
**at least five** must be outside this expanded menu (angles mod 90°):

* 0, ±atan(3/4), or 45°, with completely free centers;
* either hand of atan(1/3) ±.055 radians, with both center coordinates
  independently within .02 of ±4.6 in the box-centered frame.

No condition is imposed on the exception angles, centers or mutual
registration. This increases the previous lower requirement of four by one.
At W≤13.992 the same conclusion allows independent ±.0005 radian variation
in the first menu and .017 instead of .020 center tolerance in the second:
inscribe .9995 squares oriented at the exact first-menu angles, leave
other orientations intact and dilate by 1/.9995. Use .9995(1+.0005)<1,
13.992/.9995<14 and 4.617/.9995<4.62. This is a geometric result, **not**
a claim that five exceptions suffice.

## Replay

From Co_Kaggle/g9, with Python 3, NumPy, pandas, g++ and the pinned metric:

    python -B autoresearch/temp8/dotty_1/astra63_jointbound190/check.py /tmp/checkjoint190.json
    cmp /tmp/checkjoint190.json autoresearch/temp8/dotty_1/astra63_jointbound190/proof.json

Proof SHA256: 5eb9e115fff7bf5f7bbfc1617ae3de5ec690432ae0372844a2089be81fe92d37.
One complete replay including compilation and physical controls took 10.81
process CPU seconds, with peak RSS 84,416 KiB in Python and 111,796 KiB
maximum among child processes. Single-threaded. Pins include the companion
astra63_offbound190/{replay.py,verifier.py,seed.json} for the algebraic
angle partition, prior prices, directed geometry and four v20 control
readers. No submission or outside poses are used.

The checker never solves an optimization problem. The optional discovery
scripts find.py (individual), refit.py + net.cpp (sequential occupancy
quota) and patch.py (simultaneous) proposed integer certificates. The
individual pass used 7.11 CPU s (816,804 KiB); the final joint pass 15.58 s
(718,812 KiB); closures 3.70 s (718,812 KiB), excluding exploratory trials.
The discovery heuristics, coordinate clipping choices, floating tolerances
and solver statuses are not trusted. Both independent and joint passes
are evaluated against exactly the same poses, owner masks and prices.
The replay builds its checker temporarily and writes only the specified
proof file.

## 1. Inventory, coordinates and exact mask reduction

Take the 9,661 lattice markers (i/10,j/10), |i|,|j|≤69 and i,j of matching
parity. Only strict interior ownership is used. Because W<14, a common
arbitrarily small generic translation avoids accidental marker-edge
incidences inside the open side-14 box. The seed-region guarantee uses a
strict bound with room for this translation. Every physical unit contains
a certified subset called a mask. Different units' masks are disjoint.
All omitted markers count as unused even if some physical unit contains
them. This relaxation is deliberate.

In what follows work in **tenths**. The first menu gives 103 shapes up to
checkerboard translations:

* For (c,d)=(1,0) or (4,±3) write U=cx+dy, V=cy−dx. Each projection of
  a square spans exactly 10 or 50, respectively. A generic square contains
  all checkerboard points in the product of those two consecutive-integer
  windows. The transformed lattice projects surjectively on each axis:
  gcd(c+d,c−d)=1. Its determinant is 2(c²+d²), so the V window can be
  translated to start at zero and the U start reduced modulo 2 or 50.
  The axial family has two shapes and each tilted hand has 50. For ±3/4
  a representative has |U|≤73 and |V|≤49, hence both world coordinates
  strictly below 19 in magnitude. All masks contain 50 distinct markers.
  On the rational hands each projected coordinate occurs once. The means
  therefore differ from projected center coordinates by ≤.5. Inverting
  the map and using the wall limit gives absolute world means
  ≤70−7+7/(2·25)=63.14; the axial bound is 70−5+.5=65.5.
* A diamond uses U=(x+y)/2, V=(x−y)/2, independent integers. Pick seven
  consecutive values nearest its center on each axis. These are strict
  hits since 3.5<5/√2. Their world means are integers, ≤70−5√2+1<64
  in magnitude, so the guard is 63. One shape with 49 markers results.
* For every protected seed use the 45 hits with both translated primitive
  (3,±1) projections of absolute value ≤14. They stay strict since
  (14/(10√10)+.02√2)·1.055<.5. All eight sign/center variants are checked.

Every possible world translation of a shape respecting these guards and
containing no out-of-box marker is included. This yields 822,293 masks
for free menu centers plus eight protected-seed masks. The limits are
necessary, not assumed physically sufficient.

**Arbitrary squares.** The previous offbound190 proof supplies 1,224
submasks via 56 exact angular cells. For clarity, after the generic
translation perturb the bearing of one unit in isolation by an
arbitrarily small amount that preserves its incidence. This is not a
motion of the packing. Among translates of this square whose interior
contains no forbidden marker (outside its initial incidence set), minimize
the sum of local edge-coordinate displacements. The feasible set is
closed and bounded because a square of side 10 necessarily contains a
lattice marker. Otherwise a move further left or down would still work,
so there must be a forbidden point in the relative interior of each of
the left and bottom edges. Translate the former to zero and call the
latter D. For orthonormal edge projections u,v, the tests are

    0<u(D)<10, −10<v(D)<0;
    0<u(F)<10, 0<v(F−D)<10       (owned marker F).

All relevant differences have norm²≤200. With t=tan(angle/2), these
tests change only at roots of integer quadratics. The companion verifier
isolates them by integer square roots and rational arithmetic. Exact
critical angles are covered by the incidence-preserving perturbation.

system190.py expands the folded masks through all eight square symmetries
and translates the first marker of each to zero, obtaining 3,546 shapes.
Only remove a shape if an **actual translate of a kept shape is its
subset**. This leaves 265 possible guaranteed subsets. All parity-correct
translations inside the box yield 2,172,617 free masks. A subset need not
be a realizable pose on its own; its charges are necessary for the real
one. No D4 symmetry is imposed on the physical arrangement.

## 2. Why four budget-looking poses fail

Prices W are the fixed nonnegative integers from the earlier seed.json:

    N = 1,000,000,000                   minimum for every menu seat
    g =   796,215,191                   minimum for every free mask
    B = 189,374,393,009                 sum over all markers
    T = floor((B − 186N)/4)+1 = 843,598,253.

Suppose 190 exists with at most four exceptions. Label exactly four
seats free (demote some menu seats if needed), retaining 186 menu seats.
If all four cost ≥T, then 186N+4T=B+3, a strict **integer** contradiction.

Cheap masks with price <T form 142 canonical classes before the corner
guard. If there are hits reaching independently ≥65 in two signed axes,
the same physical square strictly contains the corresponding (±60,±60).
Indeed its half-extent h is in [5,5√2]; the signed center coordinates are
at least 65−h>50+h and strictly less than 70−h. Each displacement to the
corner marker thus has absolute value <10−h. Its projection on either
local axis is strictly less than (10−h)h/5≤5. Add this marker. It raises
68 cheap translations (nine classes) above threshold. There remain 1,064
cheap masks, distinct full D4 images of 133 classes. graph.cpp verifies
the entire classification, not just representatives.

**Physical backtest.** One genuine low-cost role is (−4.6,−3.6) at −.32
radians. Use its four quarter-turn images. Each owns exactly the cheap
class #124, cost .809640127, even over ±.0005 xy and ±.001 radians
(directed-interval incidence replay). The four roles are physically
compatible and price-only accounting leaves .135832501. Generate a
7×7 centered diamond array plus 128 corner wall seats at W=13.991990.
At the four chosen positions compare to four upright replacements.
Delete the union of the 24 host clashes in both arms: the hard assemblies
are 177−24+4=157 each, not near-190. After multiplying centers by
1.0000002 both and the 177 control pass directed all-pairs/walls and all
four pinned readers at 13.991992598398798. Symmetric placements are used
only in this calibration, not the proof.

## 3. Multi-owner charging graph

For each cheap mask E define a sparse signed debit d_E on markers
**outside E**, integer-scaled downward by link.py, with

    sum d_E ≥ T − W(E).

For a hypothetical packing let J be its set of cheap free masks. Use
prices W' = W − sum_{E in J} d_E. A debit can only matter on one of
these ownership rows Q:

    type                          permissible debit summed over Q
    menu mask                     W(Q) − N
    noncheap free mask            W(Q) − T
    cheap free mask               0
    singleton unused marker       W(Q).

For every occupied Q all the other masks in J must be disjoint from Q.
The debit of a cheap Q on itself is zero. At most three other cheap roles
can affect a free Q and at most four can affect a menu or unused row.
If no limit fails, sum the four row types over the partition of all
markers. The 186 covered seats still contribute ≥186N, every noncheap
free seat ≥T, every cheap one ≥its original W(E), and the rest ≥0.
But the new total is B−sum d_E, so moving these debits back gives
186N+4T≤B. Impossible.

The key is checking failures **jointly**. For each Q keep only owners E
disjoint from Q with a strictly positive d_E(Q). Build compatibility by
disjoint occupied marker sets. Enumerate every clique up to the stated
3/4 limit. Stop a branch at its first capacity overrun; retaining even
those subsets is conservative. Zero or negative contributions cannot
cause a failure; deleting them from a failing clique retains a failure.
Symmetrize the failures and remove supersets. Thus any hypothetical
packing with four free roles must contain at least one of the recorded
primitive conflict sets. A conflict is a hole in a certificate, **not**
a feasible replacement.

    Same inventory and fixed prices       independent     sequential joint
    Owner-row overrun branches                  3,065                  753
    Primitive conflicts after D4 completion    1,268                  136
    Primitive orbits                            161                    17

The second debit set reserves capacity already claimed by other potential
owners before repricing a new role. Its final exceptions are **16 pair
orbits and one four-way orbit**. In the latter, IDs [16,116,892,924]
correspond to canonical shapes 11,23,120,124 with the last three reflected
across the main diagonal. No subset of the four is a recorded failure.
The extra test is genuinely joint. The checker recomputes these exact
orbits before accepting todo.json.

## 4. Resolve all 17 remaining branches

Do not add conflicting debits. For each primitive orbit reserve the
union of its m=2 or 4 cheap masks and **restart from the original budget**.
On the complement apply the independent signed correction in closures.json.
Check every unused marker nonnegative, every disjoint menu/seed mask ≥N,
every disjoint free mask ≥g (even without the corner enhancement). If the
remaining total R satisfies

    R < 186N + (4−m)g,

the obligation is impossible even with arbitrary centers and bearings
for all uncommitted free roles. The smallest strict deficit is 11,314,258
in integer units, or .011314258. The quartet deficit is 1.243118297.
All 17 branches close. This rules out ≤4 exceptions, not the unrestricted
n190 problem. A future construction should spend at least five genuinely
new roles, not an isolated quartet of cheap carriers and menu neighbors.

