# n58: crossed turning defects and exact local two-support stitches

**No score offer or 58-tile packing.** The geometry family was rejected before fitting. No submitted coordinates were imported, not even S13 n55. All witnesses are ordinary unit squares scored through pinned v20 and all four parser routes.

## Complete crossing experiment

Start from one independent tilted junction. Grow two intersecting, perpendicular defects with separately varying angles, bearings, and staggered curvature, so each arm is not a straight rail. Arc increments are the actual first separating support contact between the two square shapes. Optional re-entrant stitches meet two actual nonparallel support lines from consecutive arm squares and must be wall-fit and disjoint from the entire base. The tested pool contains at most 88 such stitches per core, not all possible stitches.

From a predetermined sample of 500 tags at each width, choose 112 actual four-way cores of greatest material count. A joint marker/chord MILP permits any noncolliding subset of its stitch poses and **arbitrary continuous positions of remaining upright tiles**, rather than assuming rows or banked center positions. Every upright tile strictly contains at least one intersection of the seven horizontal and seven vertical strike lines because each line spacing including the wall gaps is less than one. Assign distinct intersections to upright tiles, forbid markers covered by the selected material, and charge one unit to both corresponding line budgets. Each selected tilted tile pays its true continuous chord length on each line. An additional known necessary angle-credit sum applies to the actual selected inventory. The relaxed line budget still need not imply coexistence, so the optimized count is an upper bound only.

| Target box | Optimal conditional cap | Best actual stitched pack | Best matched actual unstitched count |
|---|---:|---:|---:|
| 7.99995 | 54 | 42 at 7.9999479 | 47 |
| 7.980 | 54 | 41 at 7.9799979 | 45 |

All 224 MILPs reported optimality. The unstitched arms have the same base-cross material and are checked with the same physical pair separation logic, but the best unstitched count is only a comparison, not a saved score offer. Optional stitches won 0/24 matched cases at each width in actual count. The true tilted assemblies consume too many complementary upright apertures. This does not exclude other motifs, slots, angles, unsampled geometries, or additional arbitrary tilted fillers instead of those in the finite stitch family.

## Physical control and interrupted second design

An independent construction derives n52 side 7.707108793318582 from two triangular axis staircases, two opposite corner squares, and eight 45-degree diagonal squares at coordinates spaced by sqrt(1/2), with tiny positive clearance. This validates the evaluation and actual high-count construction but is not the crossing topology or a new score.

The second, structurally different experiment released two complete shoulders/end chambers from the analytic construction. It rebuilt with continuous Minkowski center regions around residual material and contact/area samples at several bearings, allowing mixed-angle pieces off the original diagonal. The VM disconnected after the strict console printed task index 39; all observed successes were still n52 and no complete second ledger was saved. The retained strict CSV physically passes at n52 with side 7.707108793318582, no new count. No stretch or count-neutral variant finished. An incomplete finite search is not an impossibility certificate.

## Replay

From the G9 project root:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    R=/tmp/n58-crossweave
    python -m autoresearch.temp8.dotty_1.ultra_58_crossweave.crossweave "$R/joint"
    python -m autoresearch.temp8.dotty_1.ultra_58_crossweave.shoulders "$R/shoulders"
    python -m autoresearch.temp8.dotty_1.ultra_58_crossweave.receipt "$R"

The first command reproduces the completed experiment and positive control. The second runs the full attempted secondary test; archived output for that test contains only its interrupted strict witness. The independent receipt command verifies the saved physical CSVs plus all table and ledger counts. Dependencies: NumPy, SciPy with HiGHS, pandas, GEOS C (secondary only), shared n318 strike/SAT utilities and pinned v20. Primary evidence is `joint/report.json.gz` (the archived original JSON in gzip form), with short `receipt.json`; `verified/` was a coarser early variant and is not the final primary experiment.
