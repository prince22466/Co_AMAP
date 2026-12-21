# Round 24: resource side of the +3× rung met; chemistry still fails

| Measure | Result |
|---|---:|
| Unchanged Submission 14 cost | 3,355,599,588.32 |
| Fully verified best entering and leaving the round | **1.851791×** (R19) |
| Additive round target | **4.851791×**, cost at most **691.621M** |
| New candidate's exact circuit bill × measured normalization | **628.441M**, equivalent to **5.340× before rejection** |
| New candidate's word-level errors vs 0.020 Ha per gate | **E1 0.087624 Ha, E2 0.346503 Ha** |
| Official outcome | **Rejected; no new verified score** |

This is a fixed FeMoCo molecular chemistry experiment scoped to the
DFTHC-SOS segment. The lookup is real: all **245,760** dirty, padded,
XOR and undo checks passed. Independent operation-count and word audit
found **8,857 forward Toffolis**, **24,693 total**, scored Q391, peak
ANGLE Q120 and effective normalization **65.089945**. The unchanged
official scoring function rejects the candidate on both accuracy gates.
There was no official acceptance run and the +3× goal has not been reached.

## What moved the result

1. **Redistribute physical orbitals between groups**, then optimize the
   orbitals and coefficients together before encoding the chart. The
   matched b7 R33/B59/C28 nonlinear sweep reduced rounded E2 from
   **0.777614 to 0.436154 Ha** after equal post-fit sweeps. Fixed
   final span still has a **0.168208 Ha** lower bound: weights alone
   cannot reach the chemistry gate on this geometry.
2. **Rotate pairs of physical coefficient columns and native offsets
   together** in each group. This leaves the molecular tensor, one-body
   contraction and E1/E2 unchanged while reducing the weighted coefficient
   one-norms. Measured `lambda_eff` dropped from **76.9656 to 69.9833**.
   Re-emitting the lookup using the actual 76 one-body words lowered the
   pre-rejection product from **743.582M to 676.124M**, with no assumed
   normalization. See [wide geometry, exact circuits and rotation](wide/README.md).
3. **Jointly improve the chemistry and measured budget in a second sweep.** The
   stronger b7 chart reaches **0.346503 Ha E2** versus **0.430230 Ha** frozen.
   The one-body fit and physical channel rotation then lead to the round
   champion shown above, with **9.14%** resource margin. Its fixed-span
   floor is still **0.140537 Ha**. See [the verified lookup and matched follow-up](followup/README.md).
4. **Keep a separate broad-chart control.** The b6 R30/B60/C24
   simultaneous curvature-aware update beat its matched frozen word
   fit, **0.604392 vs 0.724338 Ha**, at 7,572 exact T/pass. Its
   longer continuation reached 0.502372 Ha at 7,682 T/pass; both use a provisional normalization, unlike the measured product
   above. See [multi-group search and controls](multigroup/README.md) and [the matched continuation](multigroup/continuation/README.md).
5. **Prune routes with no credible cap headroom.** Even independently
   chosen per-batch cuts and free routing leave the tested chemistry-locked
   R19 independent-bank compressor class above **1.097631B** in its
   strongest scanned lower envelope; stock verified R19 is unchanged.
   Simple thinning of the R19 selected rows that attains the resource cap
   is ruled out by the measured fixed-span chemistry bounds. These are
   local architecture/design rejections, not a global impossibility result.
   See [milestone compiler bounds](milestone/README.md) and
   [independent shape, E1 and normalization controls](controls/README.md).

The next experiment must improve E1 and change the E2 geometry without
losing the roughly **9.1% real budget margin**, or find a shape with
more headroom at a comparable error. Keep progress toward the separate
30× resource budget distinct. Since the verified best did not change,
the next round target remains 4.851791×.

**Pinned evidence:** [independent word and resource audit](followup/exact-audit.json),
[lookup receipt](followup/exact-lookup.json), [normalization receipts](followup/rotation.json).
