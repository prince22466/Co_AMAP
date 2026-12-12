# n146: a staggered join of two tilted lobes and a counted 96-seat rewrite

**No score offer.** Both constructed layouts are literal **144** at
12.57878009015, two whole units short. They are not an improvement
for n144 (the 12×12 grid is better). Neither an n146 fit nor a vacancy
search was attempted. No incumbent pose, external layout or target
geometry is read by these constructors.

## Reallocation and material accounting

Required n146 below 12.583782190151872; test W=12.57878219015.
Use a 12×12 upright nominal grid, each seat with either wall phase on
each coordinate: x=i+.5 or i+.5+δ, likewise y, δ=W−12. The code
insets the walls by 1e−6 and uses pitch 1+1e−7. Each nominal seat's
four modes are mutually exclusive. In rotated axes u=(x+y)/√2,
v=(y−x)/√2 build two five-layer lobes with five real units each
layer. At grid phase breaks (4,4) and (8,7), their relative shift
is 7/√2 along u and −1/√2 along v. A **nonintegral transverse register**
allows the staggered interfaces to mesh instead of leaving a central
void. Move the first center by (−a,−a), the second by (+a,+a). The
inner rows clear at 7+4a≥5√2. The nominal support budget against
the individual lobe shoulders is 2a≤δ−(5/√2−3), giving the design
crossover W=5√2+5.5≈12.571067812. This algebra is a construction
threshold, not a general lower bound. The actual choices include
positive separation and are checked directly.

Individually each lobe blocks 24 nominal upright seats. The two
24-seat sets do not overlap. If the remaining seats were independently
reusable we'd have 50+96=146. But combining the SAT masks destroys
**two more seats**, (4,7) and (7,3), where opposite lobes need
incompatible wall phases. All 94 other seats can coexist. This first
layout is the saved *join*, 50 real tilted units and 94 uprights.

One contained rewrite makes both notch seats real, changing the
adjacent upright phases coherently. The 96 fixed uprights are legal.
The resulting 146 counterfactual has exactly two colliding pairs:
the new seats 94 and 95 (local zero-based indexing) versus tilted tips
24 and 25. Removing precisely those tips gives *rewrite*, 48 tilted
and 96 upright. It is not a rescued 146. Both 144s clear all 10,296
pairwise SAT checks apiece, minimum gap >9.99e−8, and positive wall
inset. Both pass the pinned v20 verifier directly from saved coordinate
text, Python float strings, pandas default and pandas round-trip.
Widths, extents and four-route checks are in geometry.json.

## Conditional optimum of the rewrite: 48, not 50

Fix the 96 named upright roles from rewrite, allowing each center
Euclidean motion ≤.005 and rotation ≤.5°. Refill is allowed *any*
common reference angle θ, any number of parallel slats with reference
u-values separated by ≥.99, independent transverse center deviations
≤.01, arbitrary positions along each slat, and independent tilts
within .5° of θ modulo 90°. This is a new slat-inventory bound: neither
a fixed contact graph nor a prescribed number or length of layers.
It is not a bound for unstructured centers or a different set of
protected seats.

Each unit contains a square of side .99 in its reference frame, since
.99(cos(.5°)+sin(.5°))<1. Use these inner proxies **only in the
upper bound**. Two in the same slat have transverse separation ≤.02,
so longitudinal centers must be ≥.99 apart. For a seat-refill pair,
let q=cos θ+sin θ in the first quadrant. The inner proxies intersect
if the center gap on all four axes is less than .99(1+q)/2.

Reflect y for the second half of the undirected normal circle. On each
quadrant split tan(θ/2)∈[0,1] into 512 equal intervals. At each midpoint
use the rational direction (C/D,F/D), obtained by the half-angle
formula. Angular variation ≤1/512 radians since dθ/dt≤2. W/2 is
rounded outward; stored seat offsets from box center are truncated
to 1e−6. All possible center norms and slat reference magnitudes are
<9. Evaluating each center projection on the midpoint rather than
the true angle costs at most 9/512. The common support threshold can
drop by at most .005(1+√2)+.5/512. Including seat movement, coordinate
truncation and slat deviations, the total possible one-axis error is

    9/512 + .005(1+√2) + .5/512 + .005 + .000002 + .01 < .048.

The wall errors are smaller. Thus in cap.py reduce the nominal pair
threshold and wall halfspan by .048. All projections are then evaluated
with integers scaled by 10⁶; all products and sums are safely within
signed 64-bit range.

In each half-open transverse bin [l,b) of length .01, express the
midpoint-axis coordinates as x=c u−s v, y=s u+c v. Expand the feasible
wall v-interval over all u in the bin. For each seat take only that
**open** interval of v where the relaxed conflicts on u,v,x,y hold
throughout the bin. Round blocked endpoints inward and wall endpoints
outward. Greedy leftmost spacing of longitudinal centers in the remaining
closed set gives the maximum count B[k] in one slat of bin k in this
relaxation; moving the first choice left never obstructs future choices.
Two occupied bins differ by at least 99 indices because their reference
u-values are ≥.99 apart. For the first k+1 bins use the exact recurrence

    dp[k+1] = max(dp[k], B[k] + dp[k−98]),  dp[j]=0 for j≤0.

The highest upper bound across all 1,024 orientation cells is **48**,
and the saved 48+96 layout attains it at θ=45°. This excludes even
a 49th in the declared slat class, let alone the required 50th.
The angular-cell bounds are recorded in cap.json. A later proposal
would need to change the upright architecture or go outside the
class, not simply tune an angle or slide these slats.

## Reproduce

From `Co_Kaggle/g9`:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    D=autoresearch/temp8/dotty_1/astra63_slats146
    python -m autoresearch.temp8.dotty_1.astra63_slats146.geometry "$D"
    python -m autoresearch.temp8.dotty_1.astra63_slats146.cap "$D"


## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xJf autoresearch/temp8/dotty_1/check_1043/n146-slats-wings-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `3d312c480b721e5c786ab496a11b326e095d50309e9f1bd2f5cc730568db864a`. Both complete sets of hard endpoints and exact certificates are included.
