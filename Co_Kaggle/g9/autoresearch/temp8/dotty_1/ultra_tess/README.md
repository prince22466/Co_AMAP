# n42: dissimilar corner/edge motifs with joint continuous translations

**No score offer.** Predeclared target n42 at side 6.9997, below the S13 grid fallback of 7. A distinct n41 incumbent gate uses 6.9266, below S13 6.92669309447. No externally imported poses, arbitrary nonlinear fit, or Kaggle upload.

## Construction and complete translation test for chosen pieces

Build axis corner stair/hook motifs with different SW/NE shapes, lateral ledge pegs, and sometimes an independently staggered axis elbow. Two unequal tilted motifs are composed of 5–11 integer-index unit squares in step, hook, strip, and irregular row shapes, with distinct Pythagorean half-angle magnitudes and both signs. The secondary test turns the motifs by a quarter turn, slides the fixed wall pegs in their own wall directions, and adds a four-corner frame with different stair footprints. The input pieces are rigid in a given case, but **both tilted pieces independently translate in both dimensions**. No bank of fixed upright filler sites or global rectangular seam is imposed.

1. For each tilted motif, intersect its wall-compatible translation box with the complement of all Minkowski collisions against the exact outer frame. This gives polygonal free translation domains, potentially disconnected or nonconvex.
2. Constrained triangulation covers both domains. For each triangle pair P,Q, the set of possible relative translations is the convex Minkowski difference Q−P (convex hull of the nine vertex differences).
3. Subtract the union of all forbidden inter-motif relative translations from Q−P. If a valid difference d remains, recover an absolute translation in P∩(Q−d); translate the second piece by that plus d. Thus the collision test does not require disjoint module bounding boxes. This checks all translations for these fixed shapes and bearings, not a phase-grid sample.

Negative tests shrink all collision obstacles by a nominal unit-side guard 7e−8 and expand the nominal wall translation boxes; positive outcomes also check stricter geometry and the actual final export. This is a conservative double-precision configuration-space test, **not** formal interval arithmetic. Triangle-area conservation is asserted on every free-domain decomposition.

## Bounded results

| Scope | Pairs where *each* tilted motif individually fits its frame | Relaxed joint survivors |
|---|---:|---:|
|n42 at 6.9997, original unequal corner frames|507|0|
|n42 at 6.9997, slid-peg/quarter-turn and spread-frame transfer|1,553|0|
|n41 at 6.9266, original frames|244|0|
|n41 at 6.9266, spread-corner transfer|1,344|0|
|n41 at 6.9997, slid-peg transfer|86|0|
|n40 at 6.9997, three original asymmetric frames|563|0|

These **4,297** viable-in-isolation motif pairs required 147,147 triangle-pair overlap checks. In particular **2,060** full-count n42 candidates fail even with both shapes granted independent continuous shifts and guarded geometry. No case supplies an offer, and no free fitting was started. This rejects the specified rigid shape/angle/frame families at the tested boxes, **not** other shapes, bearings, continuously deforming pieces, or general n42 packings.

## Exact constructive controls

- **Nine** at side 3.00001156730014: unequal L-triomino and domino interlock around a four-square scaffold with module AABB overlap greater than 0.85 square units.
- **Five** at side 2.707111711183078: the same joint solver seats the remaining axis corner square and differently oriented central diagonal from independent domains.
- **Forty** at side 6.8610001172200015: two independent unequal 4-/12-tile shoulders at distinct bearings around the analytic four triangular stairs. The solver discovers both translations; this is an independent constructive control at the larger scale, not an improvement over S13 n40 6.8284271247.
- An intentionally overfull ten-square frame test is rejected. All positive witnesses pass pinned v20 via text-preserved coordinates, Python float strings and default pandas parse-and-save.

## Replay

From `Co_Kaggle/g9`:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m autoresearch.temp8.dotty_1.ultra_tess.cspace --out tess_run/probe --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_tess.transfer --out tess_run/final_transfer --baseline submissions/submission_13.csv
```

Receipts: `probe/receipt.json` and `final_transfer/receipt.json`. Tested with GEOS 3.13.1 (CAPI 1.19.2). All positive witnesses were independently accepted by exact evaluation and both pandas serialization paths. None is a competition submission.
