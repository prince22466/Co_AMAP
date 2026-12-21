# Round 28: wider physical groups and the width-price boundary

Fixed original FeMoCo instance and official, unchanged chemistry/resource APIs. All prices below are *before rejection*, not a new official score. E1 and E2 must each be ≤0.020 Ha, and the 4.851791× milestone requires cost ≤691,620,776.85. The wider chart still fails E2.

## Measured chemistry and controls

Start with the exact Round 27 R33/B59/C28 seed (E2 0.1475661542, SHA-256 `8b087145d8783d685fd5c5bf03237a430e8cf2ea3dc76dbf9f1d500be6d2ca51`).

| Same R33/C28 | Provenance | Exact decoded E2 (Ha) | Unrestricted physical-row union floor (Ha) |
| --- | --- | ---: | ---: |
| B63 zero-weight duplicate, then matched coefficient refit | zero unique append words | 0.147409326 | 0.049857312 |
| B63 exact local-only selection, frozen words | 132 unique append words | 0.138815143 | 0.047382526 |
| B63 quota-aware selection, frozen words | 132 unique append words | 0.138842905 | 0.047222155 |
| B63 quota-aware selection and joint old/new movement | 20 visits; 1,144 old and 80 new row moves | **0.135822183** | 0.045732974 |
| B69 quota-aware selection, frozen words | wider matched comparator | 0.131347773 | 0.038646953 |
| B69 quota-aware selection and joint old/new movement | wider experiment, pre-physics cost screen | **0.127127357** | 0.037332905 |

Each group proposes legal, quantized rank-one rays from local residual couplings and the dominant joint complement modes of (2CC^T+D^2), where (C) is the outside-to-inside block of the target and (D) the outside-to-outside block in the inherited span's orthonormal coordinates. Test candidates using the exact rank-28 PSD capture in a bordered local subspace. Local-only chooses its best exact capture; the quota-aware arm chooses among profiles that retain at least 90% of the best local capture to add a direction with stronger complement coverage. The complement branch refines both inherited and added words in the first 20 score-ordered groups. The frozen comparator makes the same visits without retraction, then both get the same three global coefficient refits. This separates width, complement selection, and retraction:

- Width is an E2 win: local-only 5.83% below the duplicate refitted control.
- The complement tie-break by itself reduces the unrestricted floor slightly but **does not improve E2** versus local-only.
- Reoptimizing old and new geometry lowers E2 **2.18%** relative to matched B63 frozen words and **3.21%** relative to matched B69 frozen words.
- Unique integer word count is not a theorem about independent directions or attaining the gate; final unrestricted floors still exceed 0.020 Ha.

## Exact physical B63 result

- **E1 0.01705431525 Ha (pass); E2 0.135822182824 Ha (fail)**.
- Effective λ **59.699105106**; raw Λ **342.99990766**; gap **5.23526548 Ha**, in domain.
- **9,979** angle T/pass; **26,953** total T; Q **122 peak / 391 scored**.
- **491,520** independent checks: dirty words, live/padded addresses, forward XOR and undo. Exact unchanged score/resource API agrees with emitted lookup.
- Pre-rejection cost **629,146,362.15** (cap met); conditional ratio ≈5.334× **only if E2 passed**.
- Final normalized archive SHA-256 `8f2030576c5cf4323c52780f1c0aac7f8d2078fdd30913b66373d059c8a7ef06`.

Same final word table using the earlier fixed paired-page compiler: 9,984 angle T/pass, cost 629,379,785.65. The new nonidentity high-wire orientations and per-batch bank split save just **5 Toffolis per pass** at this shape. This is a validated small circuit change, not the cause of the significant chemistry gain. Logical orientation only renames which physical wires implement each high address coordinate, preserving exact live and padded behavior. Two known-answer tables independently tested nonidentity permutations, differing bank sizes across the same circuit family, and static-to-emitted count equality.

## Reproduction

Use single-threaded NumPy/SciPy/BLAS and the pinned official Submission 14 archive `$S14`. Define `$R27_SEED` as the normalized R27 seed identified above, `$OUT` as a new output directory, and place the earlier FeMoCo research modules on `PYTHONPATH` (`quantized_pursuit`, `teacher_union`, `wave_profile`, `donor_reallocation`, `paired_price`, `prefix_dfs`, and `compact_qrom`). Define `$R27_FRESH`, `$PROFILE` and `$ONEBODY` as the directories containing the earlier `paired_pages.py`, `normalize_light.py` and `polish_e1.py`.

```bash
python test_oriented_pages.py
python quota_width.py "$S14" "$R27_SEED" "$OUT/b63" --extra 4 --steps 32 --adapt-visits 20
python quota_width.py "$S14" "$R27_SEED" "$OUT/b69" --extra 10 --steps 32 \
  --adapt-visits 20 --modes global global-adapt
python "$PROFILE/normalize_light.py" "$OUT/b63/global-adapt.npz" \
  "$OUT/b63/receipt.json" global-adapt "$OUT/normalized63"
python oriented_pages.py "$OUT/normalized63/chart.npz" "$OUT/b63-static" --J 5
# E1 optimizer caps effective lambda at round cap/(initial static TQ + 50,000).
TQ=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["plans"][0]["cost_TQ"]+50000)' "$OUT/b63-static/receipt.json")
python "$ONEBODY/polish_e1.py" "$OUT/normalized63/chart.npz" "$OUT/b63-polish" \
  --arms alternating --iterations 32 --rounds 18 --max-cost-product "$TQ" --stop-at-E1 .0175
python oriented_pages.py "$OUT/b63-polish/alternating.npz" "$OUT/b63-exact" --J 5 --emit
python "$R27_FRESH/paired_pages.py" "$OUT/b63-polish/alternating.npz" "$OUT/b63-earlier-paired" --no-dirty
```

Receipts are text only. Weights, circuits, and original data are not included.

## Width boundary and B69 headroom

Holding the final B63 chemistry and exactly the same nonzero coefficients fixed, zero-weight duplicate rows give this **compiler-only** width ledger. λ stays 59.699105106 up to roundoff; B64/B65 were statically priced, not independently dirty-replayed in this counterfactual.

| Width | Fixed T | Scored Q | Static T/pass | Pre-rejection cost at matched λ | Under cap? |
| --- | ---: | ---: | ---: | ---: | --- |
| B63 | 6,995 | 391 | 9,979 | 629.146M | Yes |
| B64 | 7,931 | 394 | 10,288 | 670.526M | Yes |
| B65 | 7,952 | 410 | 10,531 | 710.165M | No |
| B66 | 7,956 | 410 | see receipt | 710.752M | No |
| B69 | 7,968 | 410 | see receipt | 736.991M | No |

B64 therefore pays a discrete +936 fixed Toffoli jump before the B65 scoring-register jump of +16 qubits. Independently fitting a real B64 chart gave **0.137313931** fixed vs **0.134009252** adaptive E2 and a 0.044177688 union floor. Its static λ ceiling is **61.56861**. The padded counterfactual does not establish a physical λ/E1 result for this fitted B64 chart.

The real B69/C28 chart's physical preparation measured E1 **0.10122319**, λ **53.54859**, and exact static λ ceiling **56.10217** before a TQ buffer. With a 24,000 TQ buffer, the bounded three-iteration warm/cold screen measured the following with the unchanged word evaluator:

- Cold: E1 **0.03718769 Ha**, λ **55.91347**.
- Warm from the B63 physical one-body frame: E1 **0.03412496 Ha**, λ **55.91402**.
- Both keep E2 **0.12712736 Ha** and fail E1. Neither was emitted or dirty-replayed. That is a negative bounded experiment, not a proof that C28 cannot attain E1 at this price.

```bash
python width_ledger.py "$OUT/b63-polish/alternating.npz" "$OUT/b63-exact/receipt.json" \
  "$OUT/width-ledger.json" --widths 63 64 65 66 69
python quota_width.py "$S14" "$R27_SEED" "$OUT/b64" --extra 5 --steps 32 \
  --adapt-visits 20 --modes global global-adapt
python oriented_pages.py "$OUT/b64/global-adapt.npz" "$OUT/b64-static" --J 5
python "$PROFILE/normalize_light.py" "$OUT/b69/global-adapt.npz" \
  "$OUT/b69/receipt.json" global-adapt "$OUT/normalized69"
python oriented_pages.py "$OUT/normalized69/chart.npz" "$OUT/b69-static" --J 5
python warm_boundary.py "$OUT/b63-polish/alternating.npz" "$OUT/normalized69/chart.npz" \
  "$OUT/b69-static/receipt.json" "$OUT/b69-warm" --steps 3
```

The published matched receipts are compacted to keep the final digests, controls, group-level pursuit summaries, and all geometry visits. The script emits full candidate details locally.
