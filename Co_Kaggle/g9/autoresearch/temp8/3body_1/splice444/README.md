# n403 → n444: same count, genuinely different cuts, no side gain

**Stage 1 only** (board `4925a9ca`). Both the crossed and straight first
witnesses retain 444 real units. Both pass all three v20 parser routes at
**21.564936347220328…**, versus S13 scalar **21.56469316774955**. The cut
changes material, not the score. No n444 target poses, external data, refit,
frame export, further count, or submission. The 21.56450 follow-on threshold
requires about .00043635 contraction after all clearance and transport costs.

| Result | Crossed | Straight |
|---|---:|---:|
| Eligible pairs / 496 | 8 | 8 (same pairs) |
| First parent pair | 2,12 | 2,12 |
| Parent A / B selections | 105 / 339 | 63 / 381 |
| Retained marked sites A / B | 65 / 3 | 2 / 65 |
| Steep units (>1°) | 75 | 75 |
| Smallest SAT gap on 98,346 pairs | 2.9999998e−8 | 2.9999998e−8 |
| Common near-contact dropped, A labels | 6,27 | 60,65 |
| Opened SAT gap | .0018704953 | .0018704953 |

Each first witness was checked on literal, pandas round-trip, and pandas
default CSV transports. In addition to center-gap checks we project actual
vertices on all four face axes of all pairs independently on each transport.
The hash records the in-memory CSV and not a candidate submission.

## Supply and selection

Use only the pinned S13 n403 source (hashes in `material.py`), whose literal
v20 side is s=20.564935730272258…. Center its envelope in [0,s]². Take the
eight local D4 views: optional x reflection, then 0,1,2,3 quarter turns. With
δ=s−20, add 20 uprights flush right at y starts δ/2+j, j=0,…,19, and 21
flush top at x starts δ/2+i, i=0,…,20. The well-separated short column ends
at 20+δ/2 < s. Four outer mounts reflect the whole arrangement in x and/or
y. Parent ID is 8·mount + orientation, mount bits 1=x, 2=y. Dilate centers
about the box midpoint by 1+3e−8 once. All 32 pass the complete pair/wall
gate at gap ≥1e−8 and side ≤21.5649365.

The donor marks the 71-tile co-angular component (folded yaw >1°,
relative angle <1e−5 rad, SAT gap ≤1e−7). It has 40 endpoints touching
uprights (yaw ≤.0001°). A marked pose counts as unique if no opposite
pose is within **both** 1e−6 Euclidean position and 1e−6 rad modulo π/2.
Require two or more retained unique marks and at least one omitted unique
contact endpoint **per parent**. Those contacts are not proved load bearing.

Each independently legal parent forms one side of a bipartite graph. Put
an edge for every cross-pair with SAT gap <1e−8. The 1.414214 center
radius safely includes them: the Minkowski support radius is ≤√2, and
a uniform 1e−8 outward shift of its face inequalities increases radial
reach at most 1e−8/cos(π/4). All 496 graphs have a perfect matching m:
every maximum legal union uses exactly one vertex of each matched pair.
Set zᵢ=1 for Aᵢ, zᵢ=0 for Bₘ₍ᵢ₎. A conflict Aᵢ,Bₘ₍ⱼ₎ gives zᵢ≤zⱼ. All
vertices of a strongly connected component (SCC) therefore agree. The
reachability closure of forced ones is the smallest positive choice.

* **Crossed.** Enumerate unique retained A pairs and eligible B pairs
  outside their closure. Demand proper segment intersection of these
  two pairs of actual centers (opposite orientation signs, absolute
  determinants >1e−6). No line can separate those selected labels.
  Try every omitted unique B contact endpoint as an additional forced
  one; accept if the closure keeps both B marks and still omits at least
  one unique A contact endpoint. Every feasible cut containing the
  chosen positives contains this closure, so no extra free bits need
  to be guessed. This is a sufficient crossing criterion, not a census
  of all nonstraight partitions.
* **Straight.** Along ±x, ±y, ±(x+y), ±(x−y), choose A below or at a
  projection threshold and B strictly above it. Group all equal events.
  Admit only exactly 444 selections and no active conflict interval
  [projection(A),projection(B)). This covers these eight signed
  directions only. Stop at first qualifying threshold.
* **Finite decision.** Stop each arm at its first hit per pair.
  In 488 pairs the entire marked component of each parent is locked
  into one SCC, making the material test impossible. In eight pairs
  every matched variable is a singleton SCC, although implications
  between distinct SCCs still matter. The arms passed on the same
  eight pairs. 560 compatible crossing tests of 10⁷ allowed, zero
  capped pairs; ~5 process CPU s of 150 s on one thread. Pair counts
  are not statistically independent. No optimizer was run.

## Why this is more than a label change

On [2,12] the proper crossing has absolute determinants ≥.6807. Between
the two selected layouts the smallest centered Hausdorff discrepancy of
the **center sets** over D4 is .09003719, next ≥.704. Matching indices give
the unique nearest-center correspondence (all <.5 apart). Of 75 steep
sites, 63 move >.001, 48 move >.01, and 13 move >.05; two angles change
by >1e−6 rad. At both the 1e−7 and .000437 SAT contact thresholds, 12
steep-incident contacts are exclusive to the crossed selection and 10
to the straight one. **Neither** adds any near-contact between matched
labels absent in both parents. Each loses one different common contact.
No steep wall is closer than .00848. The local opening is larger than
the desired side reduction, but it does not establish a compressible
direction or a method advantage. Contact labels here are induced by
the matching, not historical tile IDs.

## Independent four-room control and replay

Four room centers are (±1.5,±1.5). In A, the opposite same-sign rooms
are 2×2 grids turned 15°, the others upright; B is A turned 90°. Each
parent has nominal width 3+√6. Mark all control units and allow all as
endpoint tags for this mechanics check. Both cut routines produce legal
16s. Separately, taking the upright choice from each diagonal pair is
a legal nonstraight selection (room-center segments cross); the guarded
side shrinks from 5.44948987 to **5.00000012** on all v20 routes. The
compact control is not a claim that the first eligible cut minimizes side.

Tested under Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3.
From this directory, replay only the two first saved choices and compare
their audit, or repeat the complete fixed selection first:

    sh check.sh ../../../local_replay ../../../s13.csv
    sh check.sh ../../../local_replay ../../../s13.csv full

`receipt.json` holds the controls, all 32 envelope/SAT summaries, all
496 decisions, and the two saved first-choice hashes and checks.
`audit.json` is the [2,12]-only displacement, contact and symmetry replay.
A choice is stored as the hexadecimal mask of selected A indices;
the matched B complements follow from the sorted CSR matching.
