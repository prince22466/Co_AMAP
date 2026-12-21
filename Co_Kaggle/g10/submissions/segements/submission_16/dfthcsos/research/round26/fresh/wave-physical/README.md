# Round 26 follow-up: normalize the metric-wave expansion

Use the R35/B59/C28 b7 chart generated in the fresh lane from the
independently fitted 0.2042490418 Ha metric-wave archive. At identical
global coefficient sweeps, the new physical geometry reached
**E2 0.195907410 Ha** versus **0.203903043 Ha** for R33. Fixed-span
lower bound is 0.065242763 Ha. The appended group chart cannot obtain
0.020 Ha by refitting its coefficients alone.

Fit the exact physical native offset, rotate the LCU columns and
their offsets together, and recompile the actual 76 one-body rows.
The real normalized candidate has E1 **0.084109131 Ha**, E2
**0.195907410 Ha**, measured effective normalization **58.054497956**,
and independent exact resources: **9,976 Toffolis per pass**,
**scored Q393**, **peak ANGLE Q122**. All **491,520** real
dirty/padding/XOR/undo checks pass. The measured product before
chemistry rejection is **620,442,468.84**, below the first-rung
691.621M budget; both chemistry errors still fail in this checkpoint.

```sh
bash normalize.sh "$OUT/wave/R35.npz" "$OUT/wave-lookup/receipt.json" \
    "$OUT/wave-normalized" "$SHIFT_SOLVER" "$LCU_SOLVER" "$PAGE_SOLVER" 1
```

[Physical shift](shift.json) · [Paired-column normalization](rotation.json) ·
[Exact lookup, word and resource receipt](lookup.json).

## First-gate transfer on the strongest expanded geometry

The legal exact lattice/native offset fitter first passed the **0.020 Ha**
one-body threshold at step 6 and stopped at step 7 under a deliberately
conservative precompilation normalization cap. E1 **0.016688080 Ha**
passes and unchanged E2 **0.195907410 Ha** fails; no two-body row
or weight changed, as independently checked in the manifest.

Actual recompiled lookup passes **491,520** real XOR, dirty,
padding, and undo checks at **9,980 T/pass**, **27,202** total
Toffolis, scored Q393 / peak ANGLE Q122. Measured physical
normalization is **64.057101990**, measured pre-rejection product
**684,795,146.31**, which is **4.90015× conditional** and inside the
691.621M rung by 6.826M. E2 directly rejects this candidate; no full
official verification or update of verified best.

```sh
python polish_e1.py "$OUT/wave-normalized/rotated/chart.npz" "$OUT/wave-polish" \
    --arms alternating --iterations 32 --rounds 14 --max-cost-product 10750000 --stop-at-E1 .0177
python disjoint_pages.py "$OUT/wave-polish/alternating.npz" "$OUT/wave-polished-lookup"
```

[Matching E1 trajectory](e1-fit.json) · [Unchanged input audit](e1-manifest.json) ·
[Exact emitted resource and word receipt](e1-lookup.json).

## Same-word native margin refit

Holding every one- and two-body word and physical weight fixed,
apply a tolerance-aware native offset refinement targeting E1≤0.0188
Ha. The unchanged molecular kernel yields **E1 0.018741265 Ha
(PASS), E2 0.195907410 Ha (FAIL)**, with effective normalization
**62.160225671**. The circuit files are byte-identical to the
first-gate transfer, and all 491,520 tests were rerun successfully.
The measured product drops from 684.795M to **664.516806M**, 3.92%
under the milestone cap. Only E2 fails; none of these numbers is a
verified speedup or a changed official best.

```sh
python margin.py "$OUT/wave-polish/alternating.npz" "$OUT/wave-normalized/rotated/chart.npz" \
    "$OUT/wave-margin" --target-E1 .0188
python disjoint_pages.py "$OUT/wave-margin/margin.npz" "$OUT/wave-margin-lookup"
```

[Margin physical fit](margin-fit.json) · [Measured margin receipt](margin-lookup.json) ·
[Byte identity of the 15 emitted circuits](circuit-equality.json).
