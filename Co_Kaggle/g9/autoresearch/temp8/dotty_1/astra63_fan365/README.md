# n365: linked grains, not a single hinge

**Result.** In this incumbent-based chart the two end triples impose
independent angle limits. Those limits together leave room for exactly
**three** interior squares across a diagonal bridge that holds four in
S13. The upper bound allows arbitrary angles, order and longitudinal
positions of all the bridge squares. It doesn't use #40 or any prescribed
bridge face. A physical control retains all 92 support roles and realizes
three bridge positions, paying three vacancies in the wider pack.
This is not a global upper bound on n365, nor a score improvement.

## Replay

From autoresearch/temp8, with the local common evaluator and scipy/pandas:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD
    D=autoresearch/temp8/dotty_1/astra63_fan365
    python "$D/fan.py" "$D/trial"
    python -W ignore "$D/demo.py" "$D/trial"

The two scripts compare receipts and CSV byte-for-byte; --write saves
them instead. fan.py uses only Python's standard library. The source hash
is checked before filtering n365. Zero-based labels are square_id. No
donor of another size. The proof uses integer intervals at K=10^18,
outward rounding, rational decimal inputs and Taylor bounds through
degree 18 (cos) and 19 (sin) on [-1,1] with 1/K truncation pad and
half-angle reduction; π/4 and sqrt(2) are bracketed. No solver enters
the count bound. Fields with suffix K2 have units of 1/K².

## Scope of the bound

Use the box [0,W]² and the **literal** S13 reference centers (their wall
offset is about 1e-8). Define u=(x+y)/sqrt(2), v=(y-x)/sqrt(2).
Only 92 support roles are constrained. Their centers move independently
by at most .055 Euclidean. The 70 labels in the upright wall strings in
fan.py remain upright. The 22 other labels, including two shared
intersections #4 and #65, are the tilted members of the paths below.

    First triple        129 → 3 → 4 → 5 → 114
    First long run      115 → 1 → 4 → 8 → 12 → 15 → 18 → 21 → 24 → 28
    Second triple       196 → 67 → 65 → 66 → 181
    Second long run     182 → 68 → 65 → 61 → 58 → 55 → 52 → 49 → 48 → 44

The first grain has bearing -a and the second +b, modulo π/2. Angles
a,b vary independently in [.68,.78] radians. All other squares may
change bearings arbitrarily. In the region

    u28 < u < u44    and    .61 <= v <= .87

there are at most three interior squares at W <= 19.5956. The four
source roles #32,#35,#38,#41 stay inside this region under .055
independent moves, so an intact local n365 necessarily fails. The
cap even permits discarding the other 269 labels outside the supports
and original four. It does **not** prevent a new topology that reallocates
one or more bridge seats elsewhere.

The registered exclusion at W <= 19.594535464849556 also holds with
.052 center shifts of the 96 named roles and extra independent ±.00005
radian deviations of every constrained bearing. Inscribe the prescribed
square of side 1/1.00005 in each original square, using cos e+|sin e|
<= 1+|e|, then magnify the layout about (0,0) by 1.00005. The new
box has side <19.5956; every required center stays within .055
because .052+.00005 sqrt(2) W < .055. This includes the tiny source
deviations from exact orthogonality or a common grain.

## 1. Why both banks have to turn

Reflect the second bank as (x',y')=(W-1-y,W-1-x); the same local
formula then describes both banks. This is just a coordinate change;
wall bounds come from the physical box, not a new box. Write c=cos a,
s=sin a for the local bank angle a (b in the second chart). Its long
direction is U=(s,c), its transverse direction T=(c,-s).

Upright wall strings have 66 links, each with transverse offset <=.50648
including motion, so ordered centers must advance by at least 1 each.
In each local chart the long run's upright start is at least (.5,1.5).
The two ends of the transverse triple satisfy x_start>=.5,
y_start<=W-15.5, x_end<=W-15.5 and y_end>=1.5.
For each tilted link, face_guard() checks all alternate signed SAT
axes in 100 angle intervals per bank. Each possible wrong-axis absolute
projection stays at least .01062 below its threshold after .110 relative
motion, and the forward projection stays positive. Thus the paths are
necessary consequences of actual geometry, not an assumed contact LP.

Each transverse triple needs two same-angle steps plus two mixed
steps of length .5+(c+s)/2. Therefore

    (W-16)c + (W-17)s >= 3 + c + s,
    (W-17)c + (W-18)s >= 3.                            (1)

At W=19.594535465 the left side minus 3 is <-.0000732 at a=.724,
and decreasing for higher angles in the interval. Each grain must
therefore turn below .724, versus about .736865 in the source.
Independently, eight full steps after the first mixed step in the
long run force the terminal center, #28 or reflected #44, to satisfy

    U · terminal >= 8.5 + s + 2c.                       (2)

## 2. A portable arbitrary-bearing bridge inequality

Let two ordered unit squares have centers (u0,v0), (u1,v1), with
.61<=v0,v1<=.87 and u0<=u1. Their arbitrary bearings relative to the u
axis, folded modulo π/2, are A,B in [-π/4,π/4]. Set

    d_i = v_i - .47,    f(A) = clip(tan A, -.15, .15).

Nonoverlap implies the telescoping inequality

    u1-u0 >= 1 + f(A)d0 - f(B)d1.                      (3)

Proof: d is in [.14,.40]. If du>=1.12 the claim follows immediately.
Else neither transverse axis can separate: absolute projection is at
most (1.12+.26)/sqrt(2)<1. Longitudinal separation has positive sign
since du>=0 and |dv|<=.26. On the first longitudinal face it requires

    du >= sec A + sec A * T(z) - tan A * dv,
    z=|A-B|,    T(z)=(cos z+sin z-1)/2.

Subtracting the desired right side leaves a quantity bounded below by

    S(|tan A|) + T(z) - .40 |f(A)-f(B)|,
    S(x)=sqrt(1+x²)-1-.26 max(0,x-.15).

On the other face the same estimate uses B in place of A. S>=0
because on the clipped portion sqrt(1+x²)-.26x>=sqrt(1-.26²).
For z<=.30, concavity and T(.30)>.30*.40*(1+.15²) suffice since f
is (1+.15²)-Lipschitz. For .30<=z<=1.27, concavity gives T(z)>.12
and |f(A)-f(B)|<=.30. Finally z>1.27 implies both angles in absolute
value >=z-π/4. Here S(tan t) increases with t and T(z) decreases.
Seven rational intervals of length <=.05 bound S at the low end and
T at the high end, leaving >.01551 above the required .12. This
covers all bearings, including the ambiguity at ±π/4.

## 3. The shared cost

In a bridge of four interior squares between #28 and #44, (3) summed
over the five gaps requires an adjusted span of at least five:

    (u44 + f(A44)d44) - (u28 + f(A28)d28) >= 5.

Write gamma=π/4-a. The first terminal bearing relative to u is gamma,
the second is -(π/4-b). Their tangents are below .15 in magnitude,
so clipping is inactive. In the reflected frame v stays unchanged
and u becomes sqrt(2)(W-1)-u. From (2) each terminal's contribution
in its own chart is at least

    J(gamma) = 8.5 sec gamma + 3/sqrt(2)
                + (1/sqrt(2)-.47) tan gamma.

This increases with gamma. By (1), the available adjusted span is
at most sqrt(2)(W-1) minus both terminal contributions. Using the
respective angle cutoffs gives:

    W upper         a,b upper     adjusted span upper     interior cap
    19.594535465    .724          4.992757920              3
    19.595600000    .727          4.998755124              3

Thus neither an arbitrary rotation of the bridge nor changing the two
grains independently within their chart supplies the fourth slot.

## 4. Physical control, with vacancies paid

demo.py turns both banks to .7225 rad and removes #33,#35,#36.
It chooses fixed directions only to construct this one control, then
expands centers by 1+3e-8 about the midpoint. The certificate is an
independent interval check over all 65,341 pairs plus wall and support
drift checks, not LP status. It verifies:

* 362 actual squares, width 19.59405132224526. In a 19.59406 box,
  minimum pair slack >2.9996e-8, wall slack >4.3388e-6 and maximum
  displacement of the 92 designated supports <.053.
* Exactly #32,#38,#41 in the bridge interior; all designated supports
  retained. The control establishes that the bridge cap 3 is sharp,
  **not** that losing three squares elsewhere is necessary.
* The control passes every local v20 path (decimal, Python float repr,
  pandas default and pandas round_trip). Original S13 n365 passes
  decimal, Python and round_trip; pandas default reserialization alone
  reports a certified overlap. No source was changed.
