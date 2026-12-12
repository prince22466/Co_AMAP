# n115: continuous reentry capacity around independently mobile S13 material

**No score offer and no verified 115-tile geometry.** This checkpoint excludes a fairly large class of low-motion extensions of the owned n109 and n110 donors. It is not a general impossibility proof and says nothing about unrelated donor-free layouts or globally reassigning the labels. No outside coordinates or publishing.

## Model and count results

Donor labels come from the pinned S13 CSV and start registered by centering their vertex bounding box in the test box. Every labeled donor tile may change its center independently by ±r in each world coordinate and its angle independently by ±t degrees (modulo 90 degrees). They must ultimately be nonoverlapping true unit squares. Every added tile may be anywhere, at **any bearing**, not just an axis pose or sampled angle.

| Retained donor | Guard (r, t) | Strict L = 10.99995 upper count | Stretch L = 10.992 upper count |
|---|---:|---:|---:|
| n109 | .230, 12° | 113 | 113 |
| n110 | .220, 10° | 114 | 114 |
| n109 | .260, 13° | 126 | 125 |
| n110 | .230, 12° | 116 | 116 |

A count above the target is unresolved, not a compatible arrangement. With width 10.99995 and the looser all-bearing comparison that simply matches centered independent footprints, neither donor admits even one additional tile at ±.090 and ±4°. At ±.175 and ±9°, allow **any one** donor tile to fly anywhere and rotate freely while all other donors retain those independent guards. All 109 + 110 single-release cases still cap at 114. At ±.200 and ±10°, maxima 115 for both donors are only unresolved upper bounds. The single-release calculation was run at 10.99995; its bound also holds for 10.992 because centering the whole smaller box into the larger one preserves centroid-relative registration and every guard.

Physical controls only: n5 with continuously represented 45° entrant at side 2.707107581186548; own n109 at 10.949292565730246 and own n110 at 10.99678639566662 after deterministic tiny center separation to give positive parser margins. Direct decimal, Python float strings, pandas default parse/resave and pandas float-round-trip all passed, with explicit physical walls. The latter two are no-score carried donor references, not newly packed counts.

## What makes the upper bound count all the bearings?

1. Intersect each motion box with safe minimum physical wall supports. For the fully retained donor use pairwise SAT of interior nominal-bearing squares that follow the actual moving centers. Keep all signed separating possibilities when projecting the necessary disjunction back into each independent coordinate interval. No contact branch or relative pose is fixed. Single release uses wall-only intervals, so it never transfers a conclusion that depended on the released tile still being nearby.
2. Take a convex polygon lying in every allowed pose of a donor tile. On a continuous angular subarc of width g, an intermediate unit face normal is a nonnegative linear combination of the two endpoint normals, with coefficient sum at most sec(g/2). At each endpoint require the donor polygon support plus its translation-box support to be below .5 cos(g/2). This suffices at every intermediate normal. A 1e-6 extra inward guard protects floating-point construction. Apply the same construction to each complete entrant bearing bin, with no center translation included.
3. For each of 48 bins, subtract the union of the Minkowski overlap regions for these guaranteed material polygons from the generously inset wall box. Physical entrants lie in the remaining center regions for their bins. Use padded bounding rectangles to cover every connected shape, including splits where necessary. A true feasible pose has positive margin against the shrunken forbidden regions and enlarged wall box, so zero-area GEOS degeneracies cannot hide a valid pose. The single-release overlay is the full aperture plus the region covered by exactly that released donor's obstacle and no others. Only obstacles with overlapping bounding boxes can remove that region.
4. Partition the union of options across bearings into cliques where every pair of options collide. Use inscribed unit disks (center distances always <1) or SAT on common entrant inscribed squares. Thus each clique can hold at most one true unit tile, even mixing different bins. A nonminimal cover remains a valid upper bound. These are geometric, floating-point results with directed conservative guards, not rational-computer proofs. A separate long-double audit checks true continuous-arc projection extrema and reconstructs pair certificates and the partitions. The GEOS covers and interval contractions are reproducible by the primary solver; the audit does not independently replace GEOS.

## Decision and replay

No continuation that merely inserts tiles into the frozen donor, nudges all labels within the stated bounds, or frees only one substantially displaced label is viable for n115. Continue only with a credibly counted route that collectively changes multiple donor labels or a new architecture; do not use the wider unresolved upper counts as a seed-quality claim.

From the G9 project root with the pinned v20 scorer:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    R=/tmp/n115-mobile
    python -m autoresearch.temp8.dotty_1.ultra_115_mobile_aperture.mobile "$R" --polygon-only
    python -m autoresearch.temp8.dotty_1.ultra_115_mobile_aperture.outlier "$R"
    python -m autoresearch.temp8.dotty_1.ultra_115_mobile_aperture.reference "$R"
    python -m autoresearch.temp8.dotty_1.ultra_115_mobile_aperture.audit "$R"
    python -m autoresearch.temp8.dotty_1.ultra_115_mobile_aperture.summary "$R"

Omit `--polygon-only` only if you also want the coarser all-bearing box and comparison results using otherwise independent nominal squares; save this to a separate output directory so receipts stay unambiguous. Dependencies: NumPy, SciPy, GEOS C library, pandas, shared n190 aperture and n318 strike/SAT utilities. The 6.6 MiB graph ledger is in `polys/outliers.json` and is regenerated by the replay; `polys/summary.json` is the compact cross-check with hashes, maxima, and histogram. Only publish compact receipts if size is a concern.

The branch publishes the compact ledger, full guarded main report as gzip, individual reference CSVs, and full replay source. Regenerate the line-by-line outlier ledger with the published command; the parent independently checked all 438.
