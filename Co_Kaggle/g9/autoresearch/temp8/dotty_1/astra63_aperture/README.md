# Aperture-first mixed bearings: 42 upright seats, then free refill

**No score offer.** First gate is a real 56 below 8, not a local count under a
wider box. A new analytic certificate rules out 56 in one mobile aperture
class even with completely arbitrary refill poses. Two different stepped
profiles improve actual refill to 54; all three saved 54s are locally
closed to an entrant. Neither result rules out 56 globally.

## Physical method and outcome

Start with two opposed half-turn-related Ferrers banks of upright units.
A profile p is the nonincreasing column-height list padded to length 7.
Retain sum p=21, p_i+p_(8-i) ≤ 7 (one-based); at widths just below
8 the opposed columns overlap slightly at those critical seams. This
gives 99 profiles, or 50 after identifying transposes. All 42 seats are
placed *before* proposing any angled squares. No reference poses are used.

For 56 the vacancy needs 14 units; for 58 it needs 16. The main bearing
inventory is ±28°, ±34°, ±40°, ±44°. On each axis the optimistic
per-tile chord credit at pitch .999997 is at least .14980414
(1−(cos t+sin t−.999997)/(cos t sin t), t the folded angle).
Sixteen of these would give ≥2.39686, above the 2.14 required at 7.98.
The angle budget is only a necessary screen. We also evaluate a broader
comparison inventory with small angles, not assumed to pass this screen.

Search both endpoints of the clear interval on each sampled x−y ray
(step .005), not a prescribed tilt lattice or contact graph. Remove
collisions against every seat. A small forward beam retains earliest
and bearing-diverse paths; all retained poses are whole units and
verified by full pair SAT. The 9,586,688 offers across 200 runs are
individual feasible endpoint proposals, **not** jointly feasible
combinations or an exhaustive search. The assertion below for the
original symmetric profile is independent of these samples.

| W | magnitudes | 654321 total | best over 50 | profiles giving 54 |
|---|---|---:|---:|---|
| 7.99995 | 28/34/40/44 | 52 | 54 | 664311, 655311 |
| 7.99995 | 4/9/13/18/23/29/34/39/43 | 53 | 53 | none |
| 7.980 | 28/34/40/44 | 52 | 54 | 664311 |
| 7.980 | 4/9/13/18/23/29/34/39/43 | 52 | 53 | none |

Eight controls pass pinned v20 on saved decimal text, Python reparse,
pandas default, and pandas round-trip. Best 54 at 7.9799979 uses 42
uprights and 12 tilted at −28°, −34°, −40°. No 55 with a plausible
entrant, so no general pose fit. In fact, not even a 55th fits near
these particular placements:

| W used for construction | profile | all-rotation center motion excluded for an entrant |
|---|---|---:|
| 7.99995 | 664311 | .00516594 |
| 7.99995 | 655311 | .04719138 |
| 7.980 | 664311 | .01322515 |

Each bound in audit.json is for the full [0,8]². Every incumbent may
independently rotate arbitrarily and move *up to* the listed Euclidean
radius from its saved center. A new square has center in [.5,7.5]².
Split that domain into 512² closed rectangles. A KD-tree only suggests
a nearby incumbent for each rectangle. Coordinatewise triangle bounds
to every point of the rectangle include integer midpoint rounding and
truncation of saved decimal centers at 1e−8. Squared distances are
integer-checked. Even adding the motion radius leaves every possible
entrant center strictly less than 1 from an incumbent center: the two
inscribed radius-.5 disks intersect internally. The smaller-box guards
in physical/receipt.json use separate subdivisions, so their rounding
slack and bounds need not be monotone in W.

## Exact 55 upper: symmetric 654321 bank, not the other profiles

Build a 6,5,4,3,2,1 staircase of upright units flush with the lower-left
corner, and its half-turn at the upper-right in [0,W]², W<8. Each of the
42 uprights may shift **independently** inward on each component by
amounts in [η,2η], with its own η in [0,.05]. This includes flush seats
and the physically guarded placements. Every other unit has entirely
free center and angle.

Write d=x−y, s=x+y for a refill center. For angle a in [−π/4,π/4],
c=cos a, t=sin a, q=c+|t|, h=sign(a)c−t (sign(0)=1). The left and lower
walls give s≥q+|d|. A tip (i,j), i+j=7, i,j=1,...,6, with r=d−(i−j),
gives this additional necessary lower bound when |r|≤1:

    s ≥ 7 + min( q−|r|, (1−h r)/q ).

To see why it survives the slides, every allowed center satisfies s>6.2.
Otherwise its distance to the original bank is at most .2 (the bank
contains the triangle s≤6 in the box), and to the moved bank at most
.2+√2/10<.5. Write X=x−i, Y=y−j, so X,Y>−.9. Suppose the bound fails.
Then X,Y<q/2 and the refill's first-quadrant normal has projection
<.5 from the nominal corner. Moving that corner inward by (e,f)
can only hurt these three separating faces. West/south faces cannot
separate because X,Y>−1+max(e,f). To exclude a southeast normal
(u,−v) of the refill with u,v≥0, u²+v²=1, u+v=q, it suffices to show

    u(X−e) − v(Y+1−f) < .5 .

For u≥v, use X≤Y+1 and X<q/2. If u>v the left side is strictly
below .5−v²+2ηv−uη ≤ .5+η²−uη ≤ .5. For u≤v use
Y+1−f>0, X≤Y+1 to get at most u(f−e)≤.1. The northwest normal
is analogous, and southwest cannot separate. Thus SAT forbids a
violation. At r=±1 both adjacent tip bounds coincide, since
q−1 ≤ (1−|h|)/q follows from q|h|≤1. For |d|≥6 use just the wall.

Let b_a(d) be the resulting piecewise lower bound (tip formula on
[−6,6], wall on each end). The opposite bank gives
s≤2W−b_a(−d). On each piece cut at the even integers −6,...,6 the
lower bound is concave as a minimum of affine functions. Split the
domain −7≤d≤7 into thirteen strips at

    −7, −5.60, −4.63, −3.34, −2.38, −1.22, −.26,
     .26, 1.22, 2.38, 3.34, 4.63, 5.60, 7.

No two refill centers can be in one strip. To test any separating
normal, permute the two units to name the owner first. Swapping x,y
if needed and turning both units by 180° if needed preserves the
bank class and reflected strip family. Thus assume the normal is
(cos a,sin a) of the first unit, pointing toward the second. Let
U=cos a+sin a≥0, V=cos a−sin a, ρ(z)=|cos z|+|sin z|. For first
angle a at d and second angle b at e, the exact checker proves

    U [ b_a(d) + b_b(−e) − 16 ] + V(d−e) + 1 + ρ(a−b) ≥ 0.

Replacing 16 by 2W makes this strict if U>0, ruling out separation.
For U=0, every strip has width ≤1.4<√2, so the inequality already
holds strictly. The left side is concave in each d,e on the clipped
pieces, hence only strip endpoints and intervening even integers
matter. Check both affine branches whenever a tip formula is used.

The angular test is exact integer arithmetic: write tan(a/2),
tan(b/2) with separate signs and absolute values bounded by 5/12
(>√2−1). Same-sign ordered magnitudes are parameterized by
(5/12)(x,xy) and its reverse, opposite signs by (5/12)(x,y), with
0≤x,y≤1. On the true domain cos(a−b)≥0 and the sine's sign is fixed
per sector. The polynomial extension is tested on the entire larger
parameter square; it need agree with the physical formula only on
the actual angular domain. Clear the positive denominators; integer
multiples of the tensor Bernstein coefficients are computed directly.
All **1,518** polynomials have nonnegative coefficients at depth 0.
This certifies 13 more units at most, 42+13=55, not an attainment.

## Replay

From `Co_Kaggle/g9`:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    D=autoresearch/temp8/dotty_1/astra63_aperture
    python -m autoresearch.temp8.dotty_1.astra63_aperture.certificate "$D/bound.json"
    python -m autoresearch.temp8.dotty_1.astra63_aperture.refill "$D/physical"
    python -m autoresearch.temp8.dotty_1.astra63_aperture.audit "$D"

No incumbent coordinates, prior tilted core, third-party poses, external
upload or benchmark score change.


## Archived evidence

From `Co_Kaggle/g9`, extract `tar -xJf autoresearch/temp8/dotty_1/check_1013/n56-astra63-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `f9ea2805f68add9e2b0f2b5aa574c71d8edee7f2ec111fb3d693fb55800a3dfc`. For the chord test's input witnesses also extract `check_0943/n56-phasehub-evidence.tar.xz` into the same Temp 8 directory.
