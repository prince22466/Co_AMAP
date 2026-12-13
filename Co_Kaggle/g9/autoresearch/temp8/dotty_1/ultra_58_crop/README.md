# n58: all-angle rigid crop of independently owned larger layouts

**No score offer.** This donor-rigid route did not reach the first legal 56-tile gate. No external coordinates, target layout, optimizer, or GitHub writes. Sources are the 538 larger available groups in the owned, pinned S13 CSV (the n55 reference was deliberately excluded).

| Box | Largest verified crop | Source group | Whole-angle threshold |
|---|---:|---:|---|
| 7.99995 | 55 at 7.985400801971936 | n555 | All 538 donors capped at 55 |
| 7.980 | 54 at 7.882451890787631 | n88 | All 538 donors capped at 55; no 55 observed |

These actual results are both worse than the S13 reference at their respective counts. The strongest 55/54 counts were also attained in the matched 0° crop baseline. Other orientations improved the count of five strict-width and 13 stretch-width donors, but not the portfolio maximum. The held-out analytic n52 control was artificially rotated by 17.37°: zero-bearing crop only 41; search recovers and certifies all 52 in each box at side 7.923217905930889. Baseline, control and all retained physical witnesses use the pinned v20 and all four parser routes.

## Geometry

For one donor in one rigid bearing, tile extrema give a rectangle of feasible lower-left origins of the crop. Select a maximum-depth point of those rectangles with a sorted x-event sweep and y interval tree. No translations are sampled. A continuous angular interval can be screened at its midpoint: each transformed corner's displacement in either coordinate is at most `(norm(center)+sqrt(.5))*half-angle`, and the rectangular origin constraints can be expanded accordingly. If even the expanded rectangles have depth <56, the entire bearing interval is excluded.

The threshold close for 7.980 and first 331 strict-width groups used the coarse adaptive check. The remaining 207 strict-width groups (211 narrow leaves) were refined; all closed against n56. Fixed-angle lower results used 8e-7 positive wall clearance and a tiny positive separation before verification. Angular upper results use outward guards and no physical lower padding. These are conservative floating-point geometric checks, not directed interval arithmetic. The statement covers only whole rigid re-registration/cropping of these donors, not selectively moving their tiles or replacing material.

## Freely translated reentry / alternate registrations

For specific dense crop subsets, allow the complete rigid crop to move to any position that keeps it in the target box. In the static core's coordinate frame, possible entrant center walls expand by the directional slack: from `h − (L − core_max)` to `L − h + core_min` for each axis. These are nonzero where there is room for the original core to move. Guarded interiors over 48 complete entrant bearing bins and exact-shape Minkowski polygon unions give a necessary all-bearing free-center region, then compatible-cover bounds. Failing this test also prohibits keeping that entire cropped core and supplementing it with tiles from a different donor.

All 36 leading fixed crop subsets (18 per width) admit **zero additional whole squares** from these regions even after free core translation. Alternate same-count event registrations within the leading donors also fail: all 18 selected strict and 24 selected stretch subsets remain at 55 and 54. This is a finite secondary aperture sample, not a claim about all equal-count crop subsets, nor about allowing a retained square to move independently.

## Reproduce

From the G9 project root with the pinned S13 and v20 evaluator:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    R=/tmp/n58-crop
    python -m autoresearch.temp8.dotty_1.ultra_58_crop.crop "$R"
    python -m autoresearch.temp8.dotty_1.ultra_58_crop.refine "$R"
    python -m autoresearch.temp8.dotty_1.ultra_58_crop.overlay "$R"
    python -m autoresearch.temp8.dotty_1.ultra_58_crop.plateau "$R"
    python -m autoresearch.temp8.dotty_1.ultra_58_crop.receipt "$R"

Dependencies: C++17 compiler, NumPy, SciPy, GEOS C library, pandas, shared strike/aperture geometry and pinned scorer. Archive the JSON receipts, `depth.dat`/`refine_depth.dat` if desired, and retained CSVs. The compiled binaries and input coordinate bootstrap `poses.dat`/`refine_poses.dat` are never release artifacts; replay regenerates them.

The parent verified the saved exact controls independently and corrected the core-translation slack before these final overlay replays.
