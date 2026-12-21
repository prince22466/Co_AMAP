# Rank versus geometry on the Round 14 compact checkpoint

Start with the exact six-bit geodesic words, including J8 retargeted inactive branches, from [Round 14](../../round14/geometry/GEODESIC.md). Decode all physical orbitals directly from stored words. Keep those words fixed, truncate or pad the incumbent channel factors, then run five identical cyclic PSD refit sweeps at each channel cap. This tests weights only, not a new official submission. All rows use the same exact J8 lookup at 1,171 forward T/pass and peak ANGLE Q128; only the modeled stack changes. The hypothetical score column uses λeff=52, not the actual λeff of a feasible fit.

| C | Sum of stored block ranks (upper bound on actual rank) | Molecular E2 | J8 projected cost, λeff=52 |
|--:|--:|--:|--:|
| 10 | 267 | 2.872570344 Ha | 106.509M |
| 11 | 284 | 2.872503951 Ha | 107.896M |
| 12 | 293 | 2.872483451 Ha | 109.224M |
| 16 | 295 | 2.872483122 Ha | 114.711M |
| 23 | 295 | 2.872483122 Ha | 125.319M |

C11 saves 33 forward T of scenario headroom versus C12 at a cost of 0.0205 mHa of current fit error. But the fitted C11 remains below the [necessary 290 aggregate rank](../../round3/TENSOR_GEOMETRY.md) even though its theoretical maximum is 297. The C12 fit clears 290 in the *sum* of block ranks, which does not establish that the overall rank clears 290. C10's theoretical rank cap is only 270. Raising C12 to the full per-group cap of 23 recovers only 0.000329 mHa and stops fitting the resource scenario. Width alone is therefore not the binding chemistry problem on these words.

The actual R14 geometry changed 56 of 621 orbitals across three groups from R13 (ignoring global orbital signs). Applying the separate relaxed span analysis to R14 still yields a **1.364836 Ha fixed-union floor** and requires **241 new independent pair directions** if all old directions can be retained. Updating R14 by replacing fewer than 22 groups remains insufficient if all untouched group matrices stay fixed. These bounds describe this incumbent only, not different initializations.

[Rank bracket receipt](bracket-receipt.json) · [Changed rows](physical-row-delta.json) · [Span receipt](geodesic-span-receipt.json)

Use the Round 14 checkpoint (the J8 retargeted archive with digest 81fa6694…) and the unchanged [Round 13 Python setup](../../round13/sixbit/SIXTH_BIT_UNLOCK.md), including the rank module from Round 12:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$R/round15/rank_bracket/geodesic_rank_bracket.py" "$S14" "$R14_J8" bracket-receipt.json
python "$R/round15/rank_bracket/physical_row_delta.py" "$R13_ACTUAL" "$R14_J8" > physical-row-delta.json
python "$R/round14/replacement/necessary_replacement.py" "$S14" geodesic-span-receipt.json "$R14_J8"
```

The recorded J7 figures are for the J8-retargeted words, not the separately retargeted J7 words in the Round 14 report.
