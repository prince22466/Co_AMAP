# Signed-face sensitivity on four owned non-grid benchmarks

**No score offer and no physical fit.** Predeclared owned n37, n52, n148 and
n171 span mixed irregular, compact tilts, and higher-count bearing families.
For a *hypothetical* .01 shortening, their individual frame arithmetic gains
were .001644, .002699, .002831, and .001747 respectively. Excluded parked n101
and its direct framing lineage, active n274 and its n273 donor, and all other
reserved counts. Nothing sourced outside owned S13 coordinates.

## Result: curvature slack, not local width descent

| Count | Exact S13 side | Max side drop at r=.0001 | At r=.001 | At r=.008 | Best observed one-step width vs S13 at r=.008 |
|---:|---:|---:|---:|---:|---:|
| 37 | 6.598619609244365 | 1.9633e−7 | .000019639 | .001270626 | +.000036284 |
| 52 | 7.707106781186553 | 2.1529e−7 | .000021537 | .001394940 | +.000044426 |
| 148 | 12.656854249492390 | 4.0496e−7 | .000040515 | .002622060 | +.000103002 |
| 171 | 13.571428571428584 | 4.0591e−7 | .000040611 | .002630558 | +.000059989 |

The maximum drop columns are **optimistic necessary upper bounds** given
the guarded geometric model and its exact compiled-LP dual, not achievable
points. The trust radius bounds each x and y center coordinate and each angle
in radians separately, relative to the archived centered pose.
The numerical cap grows approximately quadratically between each radius:
it does not give a material finite first-order descent. No shorter physical
own-count layout in **72** branch/radius/fraction tests. No solver infeasible
status was used as evidence.

Even if all four generous r=.008 upper caps were simultaneously attained
and every useful integer frame were valid on transport, deduplicating
destination gains gives only an **optimistic .001561153** aggregate local
gain (22.0755709255 from S13 22.0771320781), before any fallback. This is
arithmetic only and is far short of the official target 22.04. At r=.001
the comparable cap is .000024114. None of these hypothetical gains occurred.
The direct .005 seed-width reduction requires leaving the tested trust boxes.

**Controls.** A true mixed-angle five-square packing has corners fixed to an
analytically sized frame and central angle .65 rad. Its analytic wall
response is dL/dθ = −.09722013548. The independently computed one-step
full-shape response at .0001 is about −.09814 (the source includes 1e−7
explicit clearance), and at .008 the exact four-route width decreases by
.00075421447 to **2.7128841238524655**. This demonstrates active angle
sensitivity, not just repacking separated axis tiles. Conversely the area-
jammed 2×2 square has relaxation cap .00022726 at .008 but actual minimum
2.000000003 after transport clearance, not below 2. A positive relaxed
movement therefore does not imply a positive physical witness.

All physical evaluations recompute true unit-square SAT and independently
clip full vertex polygons against every nearby square. The fixed branch
trials use just one LP prediction plus a deterministic uniform clearance
transport measurement per direction, **not an iterative fitter**. The four
real source shadow controls pass raw decimal, Python float strings, pandas
default, and pandas round-trip pin-v20. The n148 unpadded recentered transport
fails one or more routes; the independent padded control costs +3.4971e−8
width. Model/comparison remains anchored to the exact original S13 side,
not this padded shadow. No S13 bytes changed.

## New differential model

For a pair of squares i and j, every candidate signed normal from their
faces is retained unless it cannot possibly separate within the guarded
trust box. For a face attached to i, the oriented gap to **each** vertex of
the other square is

    g_v = n_i(theta_i) · (c_j − c_i + R_j v) − .5.

Separation is an OR over faces and an AND over the four vertices in a
particular face branch. All wall vertices use true support as well. This
avoids picking a gradient through a kink at parallel or near-tied
contacts. The convex hull of the branch-wise affine outer boxes embeds
nonnegative per-face weights summing to one and enforces the common
pose perturbation as the sum of those scaled local branch variables.
Every actual local fit must satisfy that relaxation, but its fractional
solutions need not fit any real pair.

For finite motion, the simple Taylor upper bounds are first checked, then
tightened through signed curvature: n·d has second derivative −n·d,
the rotating normal/translated center cross term is bounded by the
maximum coordinate displacement, and n·R_j v depends on the relative
angle. The upper curvature of signed wall support is also used.
The far-pair cutoff 1.48 is safe up to r=.008 since two arbitrary squares
cannot overlap at center separation above √2; maximal relative center
motion is at most 2√2 r. The possible normalized width shift is retained
over [−4,1], which includes every improving shift since an extremal
vertex cannot move inward by more than (1+√.5)r.

HiGHS dual simplex and IPM, both with **presolve off**, agree at .008.
The audit replays the LP lower bound independent of their status from
nonpositive inequality duals, equality duals and the full stationarity
remainder minimized over the variable box. All saved .008 coefficient
and dual entries are treated as exact binary fractions in this replay.
The archived start is exactly feasible in each of the six compiled
matrices. The trigonometric geometric model is guarded floating point,
not an exact interval proof of physical infeasibility. Six source/plant sets of four
routes and the planted finite endpoints were also rerun separately.

## Stopping rule

Do not reserve these counts for another local polish. For a genuinely
new geometry, use this diagnostic only to prioritize a direction that
shows a persistent normalized descent as radius shrinks and then a
four-route physical .0005+ first step. A larger topology change outside
these trust boxes is not ruled out; it needs separate physical evidence.
No new physical count was reserved.

## Replay

From the G9 project root with pinned scorer and S13:

    export PYTHONPATH="$PWD:$PWD/../.." OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    O=/tmp/n92-clarke
    python -m autoresearch.temp8.dotty_1.ultra_clarke.diagnostic submission_13.csv "$O"
    python -m autoresearch.temp8.dotty_1.ultra_clarke.audit submission_13.csv "$O"

The relevant archive is final/compact.json, final/receipt.json, final/dual*.npz,
final/shadow_*.csv, and the legal analytic-control CSVs. The initial run/
contains the unsigned trial only; the final receipt includes both guards.

Unpack `clarke-evidence.tar.gz` into `autoresearch/temp8` for archived paths. Parent independently replayed the exact weak-dual audit byte-for-byte from the saved final matrices.
