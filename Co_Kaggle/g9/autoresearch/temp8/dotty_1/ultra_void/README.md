# Void-first calibration: move the exclusion before building the packing

**Calibration only. No production target, no score offer, and no archived packing coordinates.** Four rectangles are protected empty space, not tiles. Their geometry and motion are defined before any square pose is reconstructed. The whole exclusion begins as a connected strip spanning the box and ends as four disconnected wall pockets. Both endpoints and the intervening motion preserve exclusion area; pockets do not consume additional area to make the positive control easier.

## Geometry and solver

The internal two plaques first slide in opposite directions, with disjoint vertical interiors. While attached to their walls they move to the wall midpoints. Then the two end plaques turn at their supporting walls. Disjointness during the latter motions follows from the rectangle half-diagonal horizontal margin relative to the side pockets, and from the top/bottom separation. Endpoints also have simple exact rectangular geometry.

GEOS compares physical free-space connectivity and the admissible-center domains for axis and 45° unit squares. The latter are constructed by subtracting each plaque's square Minkowski sum, and are not power-cell partitions or initialized tile placements. For the planted case the physical free space changes from two components to one; the diagonal center domain changes from empty to nonempty. These measurements sample the prescribed motion; they are not claims about exact transition times or about square movement through every intermediate posture.

After each registered topology is constructed, SciPy/HiGHS solves for continuous tile translations at the specified bearing portfolio. For each tile/void and tile/tile pair at least one signed SAT face must separate. Only face-choice indicators are discrete; no pose bank or planted tile coordinates are used. This is a fixed-bearing search with a numerical clearance guard. Solver timeouts do not prove that the tested bearing list is infeasible, and disjunctive infeasibility for that list says nothing about other bearings.

## Controls and blind strict-width diagnostic

| Calendar-independent experiment | Locked / spanning strip | Moved / wall pockets |
|---|---:|---:|
| Planted mechanism: L = 2.708, total mask area 1.39462 | Exact chamber-area cap 4; witnessed 4 | **Witnessed 5**, mixed bearing, v20 side **2.7079994020** |
| Blind diagnostic: n = 3²+1, L = 0.95×4 = 3.8, mask area 8% | All-bearing cap **8** | **Witnessed 9**, v20 side **3.1919994000**; both tested n10 bearing lists timed out |

The blind width and mask fraction were set independently of any archived layout. Its endpoint demonstrates a real gain over the locked geometry but does **not** solve the strict-width target of ten. The two intermediate snapshots and the locked snapshot returned no witness in the listed tested portfolios. This does not mean they pack zero.

All-bearing blind locked bound: a strip chamber is only 1.748 wide. Five square centers would force some pair's vertical spacing to at most 0.7, because every center lies in a y interval no longer than 2.8. If the pair's combined x half-extents are ≥1.04, the horizontal separation is at most 0.708, and the inscribed unit-diameter disks overlap. Otherwise each half-extent is <0.54, the two bearings are close to axes, and all four square separating-axis projections of the displacement are <1. Again overlap. Thus each chamber contains at most four, for a total of eight. This argument applies to the locked split, not to the connected endpoint.

## Physical audit and replay

For each retained physical witness and each parse route, independently recheck all tile vertices in `[0,L]²`, strict tile/tile and tile/void SAT separations, and pinned v20 legality. Routes are direct decimal CSV, Python float strings, default pandas parse/resave, and pandas `float_precision="round_trip"` parse/resave. v20 itself does not know about the exclusion plaques; the separate physical audit is required.

From `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=autoresearch.temp8.dotty_1.ultra_void
python -m "$D.void" void_replay --seconds 5
P=autoresearch/temp8/dotty_1/ultra_void/verified
mkdir -p void_static
cp "$P"/*.csv void_static/
gzip -dc "$P/report.json.gz" > void_static/report.json
python -m "$D.void" void_static --audit-only
cmp void_static/physical_audit.json "$P/physical_audit.json"
```

Dependencies: Python, NumPy, SciPy/HiGHS, pandas, GEOS C library through
ctypes, and the shared pinned v20 scorer and notebook. Neither S13 nor
any other archived coordinates are read. Runtime limits and solver
versions can alter fresh reconstruction; the physical audit checks the
saved witness bytes separately.
