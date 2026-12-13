# The same upright can block three tracks. Count it once.

**No score gain.** At nominal width **9.676999**, the best legal count
was **83**, not the requested 84. On all three v20 parser routes its
guarded side is 9.676999260309972. S13 already packs 83 at
**9.634757648631091**; the n84 reference is **9.697934799014925**.
The one 83 case was a known positive control in the production menu.
The included 84-square CSVs are *wider* calibrations at 9.707107042399752.
None of these files is a submission.

Unlike a pre-sampled list of centers, the solver lets an entire run slide
along its track. Unlike a fixed oblique block, it independently chooses
the length and location of each run, including leaving the track empty.
No input geometries or imported poses were used. This is a fixed family:
one of four sets of upright centers, one bearing and transverse phase per
chart, at most one touching contiguous run per row. See [PLAN.md](PLAN.md).

## One real difference between objectives

The three selected runs at the 83 control have eight tiles each. They
conflict with **11, 13 and 11** upright labels. Together they displace
**22**, not 35: the real count is 81+24−22=83. A rule charging every
row separately values these *same* runs at 81+24−35=70, and prefers
81 uprights. The two solvers make different choices on exactly the
same transitions. The comparator's returned physical layout is always
rescored using its actual union, not the overcharge.

| Actual count, shared objective | Actual count, separate charge | Production charts |
|---:|---:|---:|
| 83 | 81 | 1 |
| 82 | 81 | 18 |
| 81 | 81 | 101 |

Both arms also reached 84 in the single deliberately wider calibration.
Of the 19 wins at production width, eight use the diagonal bearing, five
use (21,20)/29, one (55,48)/73, three (15,8)/17 and two (12,5)/13.
The (4,3)/5 charts all tie. The 19 method wins are **not** ledger gains.

## Hard starting controls

Take W=9+δ. Number labels i,j=1…9. For h(k)=clip(k,l,9−l), put
its upright center at (i−½+δ[i>h(j)], j−½+δ[j>h(i)]). These 81
never overlap. Within one row x offsets are nondecreasing. Across
neighboring rows, moving one label right cannot reduce the x phase
since h changes by at most one. Equal i is handled by y, and larger
index gaps already separate positions. Each chosen upright subset
is therefore legal without grids of sampled collision claims.

For the controls, U=(x+y−W)/√2, V=(x−y)/√2. Tm in a physical corner
denotes the upright unit cells ending at positive integer inward
coordinates whose sum is at most m+1.

* **83 at production width, l=3.** Retain SW and NE T3, SE T6 and NW
  T7 except labels (1,3) and (7,9), which belong instead to the other
  corner phases. These give 6+6+21+26=59. Put an 8×3 block in
  [−4,4] × [−(W−8)/√2,3−(W−8)/√2]. The SW/NE barriers begin at
  |U|=(W−4)/√2>4, the NW and SE at V=−(W−8)/√2 and (W−7)/√2
  respectively. The available V span is >3. The block clears the
  actual walls because |U|+|V|<W/√2. The DP recovers 83 with
  independently translated rows, not necessarily this same solid block.
* **84 in the wider control, l=1.** At W=9+1/√2 the two opposite T8
  banks reach V=±½. Keep two opposite singletons (1,1),(9,9), and
  place ten at [−5,5] × [−½,½]. The singletons start at
  |U|=(W−2)/√2>5 and the tilted block clears the actual walls. Count
  36+36+2+10=84. Both DPs instead found eight tilted units displacing
  five uprights at this width.

Both explicit controls passed all three pinned v20 routes before the
production charts. Neither uses a physical dimension inferred from the
marker arithmetic alone.

## Why these count maxima have continuous longitudinal scope

In centered world coordinates choose orthonormal U=(c,s), V=(s,−c).
A track has V=j+t and successive centers U=p,…,p+z−1. A fixed z
gives a closed p interval from the four walls. For an upright at x,y
with projections u,v, separation uses either world coordinate or either
tilted axis. Put r=(1+c+s)/2. A single tilted tile overlaps iff

    |V−v| < r, |U−u| < r, |cU+sV−x| < r, |sU−cV−y| < r.

For fixed V these are either impossible or an open interval (a,b) in U.
The z-run fills one rectangle; intersecting an upright with its interior
also intersects the interior of a constituent tile. Thus the exact open
conflict interval for p is (a−z+1,b). Equivalently, the single-tile
interval has length >1 whenever the upright cuts the open transverse
strip, by projecting that positive-area slice onto U then adding one
tile width. Shared endpoints are handled by clearing exiting masks,
evaluating the endpoint, then setting entering masks. Test both walls
and each intervening open cell's midpoint. No rounding removes a
tangent. All ordering and conflict arithmetic uses integers in Q(√2).
For equal conflict masks only the longest run matters; tied starts use
the leftmost event. This dominance holds because different unit-spaced
tracks cannot overlap, irrespective of their longitudinal offsets.

For a processed prefix retain as K the union of deleted labels that
remain in any mask of any unprocessed row. An upright can be affected
by at most three consecutive rows since 2r≤1+√2<3. At a row with mask M,
both arms reach the same next key, (K ∪ M) ∩ all future reachable
labels. Shared gain is z−|M|+|K ∩ M|. Baseline gain is z−|M|, tie
broken by the true cumulative gain. Histories with the same K have
identical possible future increments, so only the best history for
each objective is needed. There is no beam or approximate pruning.

All 120 production charts finished. There were 283,118 candidate p
evaluations (146,091 endpoints and 137,027 interior representatives),
115,146 retained actions including the empty rows, at most 755 states
in a layer, and 13,241,407 production transition pairs. The exact
maximum 83 is restricted to this finite family with continuous p. No
claim covers unsampled transverse phases, mixed bearings, different
upright patterns, or gaps within a row.

## Integrity and replay

The first execution stopped fail-closed on a divisibility assertion
before any transition in chart 11: the derived phase uses a rational
bearing twice, so the common scale required C² rather than C for a
bearing denominator C. The first 11 completed charts were identically
replayed for complete records; counts and transition totals match
[initial.log](initial.log). No models or parameters were added.
Against the original 50M paired budget, charge 13,241,407 production +
114,423 wider + 1,453,008 repeated = **14,808,838**. The first execution
logged 2.17 CPU seconds before the assertion, the corrected one 9.88 s.
The latter reserved an additional five seconds of the original cap.

From this directory, the read-only replay is:

    sha256sum -c checksums.txt
    ./run.sh out audit | cmp - out/audit.json

It separately checks all 92 nonempty selected masks on **242 paths**,
using 49,410 exact tilted-tile versus upright comparisons without the
event sweep. It checks wall containment, continuous placements by actual
corner projections, the prefix and work accounting, and all six exports
on literal decimal, pandas round-trip and default. It does not rerun
the optimizer or independently reconstruct all discarded alternatives.
The trial entry point is for reproduction in a separate output directory.
Runtime and machine-specific float formatting can vary.
