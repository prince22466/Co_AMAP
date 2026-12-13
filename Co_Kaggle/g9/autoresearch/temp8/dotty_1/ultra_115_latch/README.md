# n115: wall-latched oblique connector from an open bay

**No score offer or plausible 115-tile core.** This is a donor-free material architecture for the strict 10.99995 box. No outside coordinates or remote writes. The attempted 10.992 follow-up was interrupted by a VM disconnection after 90 of 135 torso tags; its incomplete log is not a stretch result.

## Geometric design

Generate a coherent oblique torso from whole unit tiles with a concave bay cut out of its material. Three torso bearings (36.87°, 41°, and 45°), several rectangular silhouettes, staggered recesses, and analytic offsets are prescribed. This is not a full rigid plane rack, donor layout, closed ring, or fanned-row phase search.

Place a **separately oriented rigid connector** (short rail, elbow, or offset foot) by two actual nonparallel support equations: one connector extreme meets the outer box wall, and the other meets an exposed torso tile. This uniquely determines the connector translation for that shape, angle, wall and chosen contact normal. Require actual SAT contact at the intended torso tile, not merely two aligned projection lines in disjoint tangent ranges. Check all remaining body-pair collisions and box walls. The resulting material bridge touches both sides of the intended junction; no axis row starts are sampled or imposed.

## Strict preflight and four-route witness

- **135** torso tags; **20,096** collision-checked wall-to-core latches before deduplication; **18,235** distinct geometric tests after it. All reported architectures pass the actual aggregate bearing-credit test; there is no 115 candidate hidden by an angle-count shortcut.
- Maximum **108** tiles over the tested nominal events with otherwise *arbitrary continuous axis-aligned filler positions*. This uses independent unit-strike chord budgets and marker-intersection counts before any physical reconstruction. In this example all tested caps are smaller than the threshold for needing a more expensive joint column/row flow.
- For the leading 18, exact-shape 2-D Minkowski aperture intersection, joint marker/chord flow, and compatible-aperture clique cover tighten the largest necessary capacity to **107**. The same 107 ceiling holds for those 18 under independent core-tile center shifts of ±0.012 in x/y and independent angular shifts of ±0.65°, using eroded common obstacles and chord footprints. No claim is made for unsampled core/connector shapes or angles, or for larger motions.
- Best actual assembly **87 squares at 10.919953888**: 46 tilted torso squares, three tilted connector squares and 38 axis fillers. Independently accepted by direct decimal, Python float strings, pandas default parse/resave and pandas float round-trip. Real geometry is not the upper count. No nonlinear fitting was started.
- Audit recomputes the 18 two-support translations through their stored equations, verifies all nominal pair clearances, and independently rebuilds all 36 core and motion aperture records and archived clique covers. The large raw receipt records the finite preflight; compact audit summarizes it without rerunning the whole enumeration.

Since the nominal family can hold at most 108 with arbitrary axis fillers, any full 115 extension of these exact latches would require **at least seven extra non-axis pieces** outside the architecture. A move of the wall connector or nearby axis fillers alone is not credible. No assertion is made for other topologies, alternate bearings, or freely rotating fillers.

## Replay

From the G9 project root with the pinned v20 scorer:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    R=/tmp/n115-latch
    python -m autoresearch.temp8.dotty_1.ultra_115_latch.latch "$R"
    python -m autoresearch.temp8.dotty_1.ultra_115_latch.audit "$R/report.json" "$R/audit.json"

The first command writes a checkpoint after the strict box, then attempts the stretch. The archived report contains only the completed strict run; running the audit on it does not restart the interrupted stretch. Dependencies: NumPy, SciPy, GEOS C library, pandas, and the shared n190 aperture and n318 strike/SAT utilities plus pinned v20 scorer. Authoritative evidence is verified/report.json and verified/assembly_87_10.99995.csv, with compact verified/audit.json when audit succeeds.

The archived `verified/report_compact.json.gz` preserves every nominal cap in enumeration order, all 18 detailed cases, and the original full-trace SHA. Decompress next to the saved CSV and point the audit at the compact report. The output report hash will differ from the unabridged audit; geometrical checks and counts are identical. Running the enumeration regenerates the full trace.
