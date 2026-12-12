# Unequal three-grain triangular inlet

**Real local one-tile gain, no dense transfer or score offer.** This is an
empty three-face inlet, not a central hub, fixed outer donor, two-grain
neck, or a straight seam. Every rail is made of ordinary unit squares
at its own rational bearing. Two integer clearings share their same-type
upright perimeter in the paired controls. No external layouts or target
fitting were used.

## Exact constructive test

Let the triangle's three outward unit normals be nᵢ, with positive
linear dependence Σλᵢ nᵢ = 0, and let every face have support distance
r from the clearing center. A unit square with axes at θ and its
perpendicular has support hᵢ(θ) = (|nᵢ·u| + |nᵢ·v|)/2.
The eroded triangle admits a square center exactly when
Σλᵢ (r − hᵢ(θ)) ≥ 0. For sufficiency, intersect the first two
eroded lines and apply the positive dependence to the third. On each
sector between zeros of its absolute dot factors, the weighted
support sum takes the form A cosθ + B sinθ and has second derivative minus its
own positive value. It is concave on that sector, so the all-angle
minimum is attained at one of the face-parallel bearings. The three
candidate costs, optimal radius, and associated center are rational
numbers. This avoids an angle sampling loophole.

Place each retained m×d unit-square grain outside its face, with the
inner long face touching the triangle support line. Each grain has
independent length, depth, and a continuous tangential slide; both
r*−.01 and r*+.01 share those tangential slide coordinates. World
walls give a bounded interval for each slide. SAT for each pair is a
finite disjunction of linear rational constraints; require the same
separating branch at the two radii. Intersect the three pairwise
branches by exact vertices in 3D slide coordinates. The matched
normal-cone control additionally requires that no grain extends beyond
its own triangle edge tangent endpoints. The tested menu is d=1..2,
m=1..5, three normals, and clearing sides 6 and 7. Start at the highest
total rail count and skip lower counts once a feasible maximum has been
found; retain only a small section of each top frontier.

For a real guarded inlet, the long face of each retained grain must
cover the entire tangential projection of any unit square centered in
the ±.02 chart about the analytic entrant center, at all bearings.
A rational upper bound 177/250 on the tile circumradius certifies this.
Every candidate center in the chart is in the closed triangle's inward
halfspaces. If the candidate crosses a closed face, its crossing lies
within the physical grain's tangential span and normal thickness (one
or more units), so this is a real overlap. Thus the closed chart truly
has capacity zero and the open chart has capacity one, not merely a
virtual-face rule. Two independent full-unit centers cannot both lie in
that small chart. The paired layout keeps the exact same axis fillers
which are compatible with both radii, and the same outside upright ring.

## Density gate and evidence

Allowing overhang raises the exact retained rail count from 10 to
16 (side 6) or 20 (side 7) in the finite prescribed menu. Actual
centre-chart guarding preserves 14–16 and 20 respectively. A
finite exact-point axis atlas gives only physical lower counts. For
each retained placement, exact rational chord intervals and a
capacitated marker min-cut independently bound all continuous upright
filler centers (not just the atlas). Every upright consumes a full
unit chord on each assigned strike, and no two can own an interior
intersection. Strike gaps including both walls are strictly below 1.

| Clearing | Best actual opened count | Largest verified upper on sampled placements | Transfer gate |
| --- | ---: | ---: | ---: |
| 6×6 | 23 | 24 | 34 |
| 7×7 | 34 | 36 | 47 |

The physically guarded 6×6 control increases from 22 to 23 inside.
With the identical synthetic outside collar, the full closed, open,
and intact all-upright controls contain **130, 131, and 144** tiles,
and pass all four pinned evaluator parse routes. This is a genuine
local activation, but far too sparse for a dense donor repair. No
sampled fixed layout is close to passing the density gate, much less
an S13 gain. The residual caps do not bound other continuous grain
slides, different menus, or all possible three-grain architectures.
Do not start a new physical count search from these witnesses.

## Replay

From the G9 project root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.
d=autoresearch/temp8/dotty_1/ultra_tri_junction
M=autoresearch.temp8.dotty_1.ultra_tri_junction
python -m "$M.tri" "$d"
python -m "$M.audit" "$d"
```

The independent audit directly uses rational support inequalities for
collision, reconstructs the sampled min-cuts, checks physical face
coverage, and replays all saved exact physical parser controls.


Unpack `tri-evidence.tar.gz` into `autoresearch/temp8` for the archived receipts and exact controls.
