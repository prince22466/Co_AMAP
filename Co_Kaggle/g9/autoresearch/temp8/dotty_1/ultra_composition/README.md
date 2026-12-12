# Anisotropic support-owner harvest and continuous shoulder composition

**No score offer.** This compares a materially different anisotropic reusable footprint and true notched composition against untrimmed ordinary framing. It does not choose an open-n physical campaign. No outside poses, publication, or n242/n274 destination tests.

## Exact constructive arithmetic

Start with each owned packing fixed at its own bearings. Tighten any of its four sides by dropping just the tiles that attain that actual support plane. Repeat to depth three, lose at most eight labels, and deduplicate by exact retained label sets. This harvests true rectangular anisotropy from larger layouts, e.g. a top/side overhang can vanish without discarding the unaffected material. All arithmetic possible frame widths are support events w+r pitch or h+t pitch. The resulting two safe upright shoulders contribute u(r+t)-rt, with u the wall-fit number of full upright units per side. Compare every reachable count while keeping the core intact, both trimmed and untrimmed, to pinned S13 (grid if absent).

559 original donors give 800 new trims and 32,478 evaluated breakpoints. Not one original or harvested rectangle projects a strict S13 improvement under this finite ordinary-shoulder arithmetic. That is not a statement about arbitrary external tiles. To choose a physical slice, calculate conditional leverages for an extra one/two squares, excluding proposals already impossible by area, axis-only counts or necessary total orientation strike budget. These conditional estimates are prompts for experiments, not gains.

## True 2D composition beyond a rectangular frame

The upright shoulder material stays fixed; the irregular core can freely register in the independent residual x/y translation ranges while preserving that fitted ordinary scaffold. Compute free upright entrant centers relative to the **true cropped core** by subtracting per-tile Minkowski collision polygons, and the independent absolute entrant region against the true shoulders. Constrained triangulation of the possibly nonconvex relative free region allows exact geometric addition of its rectangular motion interval: sum each triangle with its shift box and union. Intersect with the absolute shoulder aperture. Outward numerical guards give a necessary physical region; distinct inward guards are used for actual realizations.

Forty stratified trimmed/untrimmed cases at opportunity widths have empty necessary free-center geometry, including large counts. A planted notched core genuinely restores a ninth unit beyond the eight from its rectangular shoulder scaffold; adding the existing notch square in the control leaves no tenth. The experiment then explicitly pays out a real shoulder tip on each side and tests for *two* mutually compatible upright replacements sharing one identical core registration. This leaves potential tip holes instead of freezing a full regular row. If the necessary entrant region spans less than one unit in **both** x and y, two replacements are impossible. Otherwise, sample safe candidate pairs and pull each back to its continuous shift set; only their exact geometric intersection can supply a shared physical witness. This final positive search is finite even though the outer one-entrant region is continuous. All stored physical controls use four pinned v20 parser routes.

## Reproduce

From the G9 project root with the pinned S13/v20 scorer:

    export PYTHONPATH="$PWD:$PWD/../.." OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    R=/tmp/composition-shoulders
    taskset -c 0,1 python -m autoresearch.temp8.dotty_1.ultra_composition.shoulders "$R/filtered"
    taskset -c 0,1 python -m autoresearch.temp8.dotty_1.ultra_composition.notches "$R/filtered" "$R/notches"
    taskset -c 0,1 python -m autoresearch.temp8.dotty_1.ultra_composition.release "$R/filtered" "$R/release"
    python -m autoresearch.temp8.dotty_1.ultra_composition.audit "$R"

GEOS 3.13 C, NumPy/SciPy/pandas, shared square SAT utilities. The filtered arithmetic, notches and release reports and exact four-parser audit are the deliverables; the early unfiltered arithmetic folder is not the final slice.

Parent replay reproduced all documented receipts byte-for-byte. The archived reports, controls, pinned sides and scalar snapshot are in `../constructive_closure/diagnostics.tar.gz` (archive paths relative to `autoresearch/temp8`).
