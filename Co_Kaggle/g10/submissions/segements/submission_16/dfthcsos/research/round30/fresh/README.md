# Round 30: redistribute width to genuinely new molecular groups

Pinned original FeMoCo data, unmodified official chemistry/resource APIs. Promoting a chart requires both errors to be ≤0.020 Ha. The first +3× budget is 691,620,776.85 in `lambda_eff × T × Q`; never treat a conditional cost or isolated lookup replay as a new official score.

## Channel migration and controlled geometry

Start from Round 29 R33/B64/C28, exact E2 **0.12892838693 Ha**, archive SHA-256 `7b71b9f31cc4ce90da930fab56661dc4cbd70218f4bcd2523f792fc038c5908e`. Narrow inherited groups intrinsically by SVD of their packed learned factors, not by dropping arbitrary LCU channel indices. Keeping plus discarding the two orthogonal subsets reproduces the original Gram exactly. Compare:

1. **Spectral expansion:** seed full new groups by pursuing physical rank-one rays from positive and cross-oriented eigendirections of the actual molecular residual.
2. **Lost-channel migration:** additionally cluster the discarded signed factors by squared affinity and residual strength. Include physical donors and packed residual/channel eigendirections from each cluster in the candidate pool. Both arms use the same exact bordered rank-limited PSD shortlist budget. Each new group is individually fitted to the actual residual, rather than copying a zero-weight neighbor.
3. **Remodeling:** keep the same seed, group ordering, rank, visits and final three coefficient refits. Compare frozen words against moving only fresh groups, or moving both old and new groups with the same rounding-aware projective cohort method.

| Chart | Arm | Exact decoded E2 (Ha) | Unrestricted physical-row union floor (Ha) |
| --- | --- | ---: | ---: |
| R36/B64/C22 | Purely spectral new groups; frozen | 0.128021412 | 0.034858687 |
| R36/B64/C22 | Clustered migration; frozen | 0.127791655 | 0.035101963 |
| R36/B64/C22 | Migration and fresh groups mutable | 0.125203295 | 0.033792711 |
| R36/B64/C22 | Migration and all original/fresh groups mutable | **0.124643762** | **0.033674162** |
| R35/B64/C23 | Purely spectral new groups; frozen | 0.128180719 | 0.037360828 |
| R35/B64/C23 | Clustered migration; frozen | 0.128226198 | 0.037365089 |
| R35/B64/C23 | Migration and all original/fresh groups mutable | 0.125656569 | 0.036303423 |

For R36, intrinsic C22 truncation initially worsens E2 to **0.134650727**. Three actual new groups then recover more than the rank loss. Spectral has 192 new encoded rows relative to the original chart; migration has 188. Migration by itself beats spectral only slightly, with a *worse* unrestricted union floor. Its better performance is on the actual grouped, limited-rank model, not a pure span gain. Moving the old groups as well as the new specialists changes 613 inherited and 126 fresh row-visits and beats the fresh-only control by 0.45%. R35 is a slightly cheaper but chemically worse fallback at this point.

**Static bill on actual learned tables:** R36 all-arm T×Q **11.443374M**, λ ceiling **60.43854**; R35 all-arm **11.314077M**, λ ceiling **61.12923**. R29 B69/C24 exact angle resource product was **12.062637M**. This compares compiler resource products, not final λ, chemistry, or adoption. The separate representative-padding table is just an early bill screen.

## Cross-group mentorship fork

From the exact R36 all-group chart, select disjoint old pairs with the largest normalized residual cross couplings and associate each with one fresh group. Each intervention keeps 40 of that specialist's 64 rays, chooses the remaining 24 from physical and signed cross-pair modes, and is admitted only by a real E2 improvement after identical three-block refits. Matched frozen groups receive the exact same schedule. Two of three bridges accepted (48 replaced rays), but rebuilding alone only changes **0.124339956 → 0.124316107 Ha**; it is not the main gain. Next use a bounded four-cycle focused retraction of the 3 fresh specialists and their six old mentors, in the same visit order as the frozen bridge comparator.

## Reproduction

Use single-threaded NumPy/SciPy/BLAS and the original fixed Submission 14 archive `$S14`. Define `$R29B64` above, `$OUT` as a new output root, and `$ORIENTED` as the earlier `oriented_pages.py`. Put the earlier approved FeMoCo research modules on `PYTHONPATH` (`quantized_pursuit`, `teacher_union`, `donor_reallocation`, `projective_cohort`, `rebuild_geodesics`, `paired_price`, `compact_qrom`). These are isolated archived experiments.

```bash
python test_migrate_width.py
python test_bridge_focus.py
python early_shape_price.py "$R29B64" "$OUT/preprice.json"
python migrate_width.py "$S14" "$R29B64" "$OUT/r36" --R 36 --C 22 --steps 22 --rows 42 --cycles 1
python migrate_width.py "$S14" "$R29B64" "$OUT/r35" --R 35 --C 23 --steps 22 --rows 42 \
  --cycles 1 --arms spectral migrate migrate-all
python "$ORIENTED" "$OUT/r36/migrate-all.npz" "$OUT/r36-price" --J 5
python "$ORIENTED" "$OUT/r35/migrate-all.npz" "$OUT/r35-price" --J 5
python bridge_focus.py "$S14" "$OUT/r36/migrate-all.npz" "$OUT/bridge" --cycles 4 --steps 28 --rows 50
```

Receipts are text only. Weights, circuits and source data are not included.

After four matched focused cycles, the rounded R36 chart reached **0.12139007936 Ha** vs **0.12431610703 Ha** for the same bridge-seeded but frozen schedule (**2.35% lower**) and **0.12433995618 Ha** for the ordinary fixed triple profile. That is **5.85%** below the original R29 B64 seed's E2. Exact decoded raw chart SHA-256 `4796d1036c69780951cc78a45f1a240c7b622f6890eb7c5a9034ca40ff568f0e`. Its unrestricted union floor **0.03279666716 Ha** is still above 0.020 Ha, so coefficient-only changes on those fixed physical words cannot meet the chemistry gate.

The actual raw table statically requires **10,951 T/pass**, scored **393 Q**, giving **11.444160M** (TQ) and a 60.43439 effective-λ ceiling. This is roughly 5.1% lower T×Q than the R29 B69/C24 physical resource bill, independent of λ and error. The R35 fallback was not physically polished or emitted.

The focused arm changed 220 inherited and 600 fresh row-visits across the four cycles. Both original and newly seeded groups actually moved. The larger gain comes from retraction of the learned groups, not the two accepted discrete bridge moves by themselves.

For the physical replay use the earlier `normalize_light.py` and `polish_e1.py`, denoted below by `$PROFILE` and `$ONEBODY` directories:

```bash
python "$PROFILE/normalize_light.py" "$OUT/bridge/bridge-focus.npz" \
  "$OUT/bridge/receipt.json" bridge-focus "$OUT/normalized"
python "$ORIENTED" "$OUT/normalized/chart.npz" "$OUT/normalized-price" --J 5
TQ=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["plans"][0]["cost_TQ"]+46000)' "$OUT/normalized-price/receipt.json")
python "$ONEBODY/polish_e1.py" "$OUT/normalized/chart.npz" "$OUT/polished" \
  --arms alternating --iterations 32 --rounds 18 --max-cost-product "$TQ" --stop-at-E1 .01945
python "$ORIENTED" "$OUT/polished/alternating.npz" "$OUT/exact" --J 5 --emit
```

### Physically qualified R36 alternate

- **E1 0.01876516507 Ha**, pass; **E2 0.12139007936 Ha**, fail.
- Raw Λ **342.38848983**, gap **5.11066627 Ha** in domain, effective λ **58.93681110**.
- **10,942** angle Toffolis/pass, **29,102** total T, **122** peak angle qubits, **393** scored Q. Exact unchanged resource API agreement.
- **491,520** independent dirty-word, live/padded address, XOR and undo checks passed.
- Exact pre-rejection cost **674,065,377.09**, **17.555M below** the 691,620,776.85 budget. The conditional ratio is 4.978152× **only if E2 passed**; no official score or full verifier acceptance is asserted.
- Final normalized chart SHA-256 `caf96c76d6a56896184dea33e4f83c67c12ee23e7055f3aa56a7d35a7db67b0f`.

Against its own exact R29 B64 parent chart, this variant reduces both E2 (5.85%) and pre-rejection cost (677.857M → 674.065M). It is not the round's strongest chemistry chart.
