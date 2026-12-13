# Can moving one existing tile make room for an extra unit square?

**Yes on damaged controls, no on these four competition targets.** Freeing one
existing square and jointly reseating it with the newcomer restored all four
planted defects in a real n=38 donor; ordinary insertion alone restored none.
In the actual score-improvement test all **480** ejections finished, and **none**
produced a new submission offer. No Kaggle score or submission was generated.

## Experiments

| Test | Joint reseat | Comparator | Interpretation |
|---|---:|---:|---|
| Six formula-generated two-vacancy fixtures (N=5/20, central tilt 15°/30°/45°) | 6/6 | 1/6 fixed-contact LP | A discrete contact change matters; positions of missing tiles are withheld. |
| Four disjoint damaged pairs in an S13 n=38 fixture | 4/4 | 0/4 insertion only | Joint repairs restore known capacity, not a better packing than S13. |
| Intact S13 N−1 donors, improved N target | 0/480 | N/A | One ejection is not enough on these tested anchors and offsets. |

Every positive in the first two rows, every intact synthetic fixture, and
every decoy layout in the second row passed the pinned v20 decimal, pandas
`round_trip`, and pandas default routes. A feasible control is not a leaderboard
gain (indeed, the N=20 mosaic is intentionally wider than the default grid).
In the synthetic contrast both methods receive six candidate angles: the LP
gets 36 ordered angle combinations, unrestricted continuous translations, a
deterministic clearance-based 0.25-grid cold start, and one frozen separating
face per pair. The joint method needs at most 21 unordered combinations. This
is the same bearing budget, not a hard equality of CPU seconds. `controls.json`
saves timings, initial guesses, restored poses and the three validation traces.

The n=38 corruption test starts from a slightly dilated S13 layout, removes
four different adjacent mixed-angle pairs in separate trials, and puts *one*
legal obstructing tile back near each pair's midpoint. Both arms use the same
5° angle menu and box. This deliberately creates a hard insertion test; it is
not a random estimate of repair success or a legitimate competition candidate.

### Intact donors: strict transfer test

| Target N | S13 donor squares | Frozen after ejection | Target side | Completed ejections |
|---:|---:|---:|---:|---:|
| 12 | 11 | 10 | 3.9999 | 55 |
| 20 | 19 | 18 | 4.9999 | 95 |
| 29 | 28 | 27 | 5.9337334627 | 140 |
| 39 | 38 | 37 | 6.8106220831 | 190 |

Each target is S13's side (grid side for N=12/20) minus 0.0001. Each N−1
layout is minimally center-dilated for safe transport, then centered or aligned
to one of four box corners. Remove each possible tile once and reseat *two*.
There were no aborted or timed-out cases and no full-sized witnesses to certify.
The best nominal separation surpluses over the five registrations were negative:
−0.73176, −0.77144, −0.81291 and −0.32851 respectively. Surplus is the SAT
separation margin between the two individually placeable new tiles; it is not
an official score.

**What changed on real donors?** Keep the evaluation box and entrant area the
same in both arms: either insert a fractional square into the full frozen donor,
or release and reseat one **unit** square with that same fractional entrant.
In centered N=39 the feasible-entrant side bracket went from
`[0.703125, 0.7109375)` to `[0.7578125, 0.765625)`. N=12 improved slightly;
N=20 and N=29 tied to the 1/128 bisection resolution. Fractional entrants are
diagnostic only; v20 has no fractional-tile submission mechanism.

## Why this isn't another sampled-center pool

1. For a chosen bearing and tile size, the allowed centers are its inset box
   minus interiors of convex forbidden polygons: each is a frozen square's
   Minkowski sum with the reflected moving square. Their vertices and boundary
   intersections form a finite arrangement, without rasterizing the box.
2. For bearings `a,b`, two placements do not overlap iff some signed square
   normal `u` separates them. Test `max(p·u) − min(q·u) ≥ hₐ(u)+hᵦ(u)`, where
   `p,q` range **independently** over their corresponding free-center sets, and
   `h` is the tile's projected half-width. A linear extremum lies on an
   arrangement vertex, even for disconnected polygonal regions. The winning
   pair of support vertices gives the positions. This is exhaustive in both
   center coordinates for fixed bearings in exact arithmetic.
3. For all ejections at once, tag each vertex by *which obstacles contain it*.
   Keep points with zero blockers or exactly one blocker. Removing an obstacle
   cannot create an intersection between two surviving boundaries. Extra
   vertices left by the removed obstacle are harmless feasible points.
4. **Continuous-angle guard:** a unit square at any angle contains a square at
   the nearest menu angle with side `1/(cos(δ)+sin(δ))`, for maximum angular
   error δ. First use 5° spacing (side 0.9590784); both movers are undersized,
   and walls/forbidden regions are additionally relaxed by 1e−8. For the only
   **two** surviving ejections, recompute on 1° spacing (side 0.9913864).
   **Neither survived.** This is strong numerical exclusion for these frozen
   configurations, not an interval-arithmetic proof or a bound on all packings.

The support computation was checked against an independently encoded mixed-
integer feasibility solver on 50 ordered fixed-angle/size cases (31 feasible,
19 infeasible); all 50 agreed. In 22 cases, regenerating clouds after physically
removing a fixed tile agreed with cached deletion support. This does not certify
arbitrary floating-point degeneracies. Full-size positives must pass v20.

## Replay / files

In the cloud checkout, from `g9-temp8`:

```sh
sh research_astra_solver/run.sh s13.csv research_astra_solver/replay local_replay
```

In the repository, pass S13's CSV, the output directory, and the directory that
contains `autoresearch/common/metric_v20.py` (normally `Co_Kaggle/g9`). The
experiment directory must be beside the existing `seam/` directory. No web,
GPU, paid machine, external layouts, or submission service is used. One CPU
worker; dependencies: NumPy, SciPy, pandas, mpmath and the pinned metric. Source
CSV SHA-256 `ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616`;
the repository metric loader enforces its v20 notebook checksum.

- **Read first:** `summary.json` (counts), `transfer.jsonl` (all nominal N−1 tests),
  `gate.json` (continuous-angle relaxation and fractional entrants).
- `cavity.py`: geometric core. `test_cavity.py` / `reference.txt`: independent
  MILP and cache checks. `controls.py` / `controls.json`: synthetic contrast.
  `matched.py` / `matched.json`: genuine donor geometry with planted defects.
- `transfer.py` and `gate.py` produce the real-donor results; `receipt.py`
  verifies their counts, box tests and parser receipts, then creates the summary.

**Next decision:** don't deepen the angle grid on these four frozen donors.
A better candidate must change something the experiment froze, such as a
larger connected set of existing tiles, or the donor/registration itself.
