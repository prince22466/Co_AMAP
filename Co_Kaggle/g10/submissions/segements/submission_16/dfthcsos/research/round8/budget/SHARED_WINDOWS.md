# Round 8: resource feasibility of shared-window word libraries

**No submission and no full official score.** This is a fixed FeMoCo76o113e
R27/B23/C16 diagnostic on the Round 6 matched post-200-step b5/b6 inputs.
The measured words retain the official Givens chart and fixed shifts.
The 0.020 Ha E2 gate and the 111.853M cost target are not changed.

## Hypothesis and implementation

With J7 and a six-bit low-address window, train K shared 64-bit patterns
per batch lane and bit-plane over original angles from **all** batches,
not independently on each delta. A live high-address window selects a
pattern or its complement, including the zero/one constant pair. The
difference between adjacent batches in one lane remains in the same
low-pattern span. On the full windows, every bit is a sum of at most K
products of a low-pattern and high-address selector plus a pure-high
offset. The final partly live window, clipped to literal zero padding,
adds at most one mixed rank: its correction has only one high-address
selector. Therefore a modeled bit's mixed matrix before deleting
dependent outputs has rank at most K+1 for the fixed unbanked split.
Proof does not require that the medoids be optimal or the input angles
be chemistry-valid.

Our concrete medoids greedily minimize Hamming distortion with weighted
valid masks: candidate templates are deduplicated full live windows,
canonicalized up to complement; the largest total distance reduction
adds the next template. The same template library is used at each
adjacent batch position. We preserve the gauge by tying the two top
bits, truncating only at the true address boundary, and letting
`batch_deltas` create zero angle-column padding. Deleting any exact
output dependencies is safe as in the pinned compiler. Search arm
`low2` models only the two least significant bits; `all` models all
gauge-independent bits. This is projection of existing words for a
resource-distortion measurement, **not** initialization jointly trained
for chemistry. It does not claim optimality over possible medoids
or window-structured molecular fits.

## Measured resource and chemistry tradeoff

All rows below use the same exact J7/L6/unbanked ANF DFS counts. Score
proxy is `52 × (fixed T + 2 × forward lookup T) × scored Q`, not the
normalization of the distorted diagnostic. Exact E2 uses the official
decoder and target with **unchanged original coefficients**, including
the original fixed shifts; the one-body word table is diagnostic only.
“Union floor” freezes projected orbitals but relaxes *all* coefficient
constraints including group boundaries, rank, and PSD.

| Bits | Mode | K | Forward T | Cost proxy (M) | Exact E2 (Ha), frozen coefficients | Union floor (Ha) |
|---:|---|---:|---:|---:|---:|---:|
| 5 | Native | – | 2,596 | 159.594 | 1.648431 | 1.065599 |
| 5 | Low two bits only | 0 | 1,700 | 125.303 | 7.555370 | – |
| 5 | All planes | 1 | 1,027 | 99.545 | 43.407253 | 9.504646 |
| 5 | All planes | 2 | **1,202** | **106.243** | 27.415556 | **8.958034** |
| 5 | All planes | 3 | 1,275 | 109.037 | 20.588456 | 8.399101 |
| 6 | Native | – | 3,058 | 186.498 | 1.065584 | 0.688516 |
| 6 | Low two bits only | 0 | 2,184 | 152.412 | 4.895037 | – |
| 6 | All planes | 1 | **1,125** | **111.111** | 23.063655 | **9.388822** |
| 6 | All planes | 2 | 1,412 | 122.304 | 17.346978 | 8.407808 |
| 6 | All planes | 3 | 1,491 | 125.385 | 15.624156 | 8.082798 |

At λ=52, the b5 K2/b6 K1 controls have forward allowances 1,348/1,144,
and the exact emitted circuits have peak ANGLE widths 115/122. Each ran
11 circuits × 4,096 inputs × 2 applications: all padded addresses, four
dirty input patterns, exact output XOR, clean phase/workspace and
unchanged addresses. Those projections edit 64.88%/83.36% of word
locations, 31.33%/38.26% of actual displayed bits. No score gate is met.

The union-span bound forms the orthonormal basis Q of the packed
projector dictionary while keeping all QR columns (even null directions,
so this can only relax the bound), and computes
`sqrt(||G||_F² − ||QᵀGQ||_F²)` for the fixed shifted molecular target
G. It agrees with the additional signed-to-PSD-rank relaxation to
roundoff for the two stated projected controls. It rules out coefficient
refits on **these** projected dictionaries, not the structured family.
The next chemistry experiment needs low-distortion templates co-designed
with molecular modes rather than more Hamming-style compression after
fitting. This is the first direct resource-only construction for both
tested precisions under 1,250 forward T, independent of lowering the
physical λ floor. Neither this observation nor the failed chemistry
implies an achievable 30× solution.

## Reproduce

Set `P` to S16 dfthcsos, `G10` to Co_Kaggle/g10, and `V` to the
unchanged official verifier package parent. Rebuild the Round 6 R27
post-200-step b5/b6 archives by the R6 exact recipe, hydrate FCIDUMP, and
set `B5`, `B6` to their paths. Match actual recipe digests in the
receipts; arbitrary inputs with these shapes do not reproduce the
acceptance/diagnostic thresholds below.

```bash
R="$P/research"
HERE="$R/round8/budget"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$P:$P/research:$R/round3/fit:$R/round3/budget:$R/round4/budget:$R/round4/precision:$R/round5/budget:$R/round7/architecture:$V"
python "$HERE/window_templates.py" --selftest
python "$HERE/window_templates.py" --out "$OUT" "$B5" "$B6"
python "$HERE/union_floor.py" --g10 "$G10" --out "$FLOOR" "$B5" "$B6"
python "$HERE/emit_controls.py" --out "$DIAGNOSTIC_CIRCUITS" "$B5" "$B6"
```

[Measured tradeoff](window-templates.json) · [Frozen dictionary
floors](union-floor.json) · [Exact semantics receipt](emitted-check.log).
