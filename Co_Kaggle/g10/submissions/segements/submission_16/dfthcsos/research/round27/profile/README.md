# R27 FeMoCo geometry: projected metric and exact lattice neighbors

This round uses only the original FeMoCo molecular target, fixed symmetry,
beta shifts, and chemical acceptance gates. The R26 physically polished
b7 R33/B59/C28 seed
`e708f2a3943502ae26e557e5cde82174653ed8ceae86187babe0354a6ca7ba87`
starts at E2 **0.177666384 Ha**. The round cost cap is **691.621M**,
distinct from the final 30× requirement. Resource products below are
conditional; no complete verification score is claimed.

## Controls and methods

1. **Continuation control.** Repeat the R26 metric-scaled variable
   projection, 85 local L-BFGS iterations and a ±7-bin continuous search
   box before the integer line trials. Use the same frozen-order geometry
   comparator and match the three final positive-block refits.
2. **Innovation metric and staged proposals.** For orbital `u_i`, let
   `f_i = packed(u_i u_i^T)` and `P` project onto the current
   group's fitted feature span. Estimate angle curvature from
   `||(I-P) df_i/dθ||²` times the local one-row contraction strength,
   floored at 10% of the full ray norm squared. The projected derivative
   discounts directions the coefficient fit can already represent. The
   cross terms `<f_j, df_i/dθ>` equal
   `2 (u_j^T u_i) (u_j^T du_i/dθ)`; these are evaluated by reversing
   the same Givens trace, and the thin SVD gives the exact span
   projection. At each group, 58 of 85 nominal optimizer iterations
   use periodic strength 0.10 before up to 27 at 0.74. Round the
   endpoint, weaker phase and midpoint at several amplitudes. Keep
   at most 22 distinct exact comparisons (the same limit as the
   continuation); regularization is never part of chemical acceptance.
   This combines a metric change with a proposal-generation change,
   so it is an end-to-end comparison, not a component ablation.
3. **Exact sequential word neighbors.** Take the same already-fitted
   geometry as the frozen control. Use the scaled first derivative
   only to *generate* up to 12 integer moves per row. Every tested
   move keeps all other current rows and refits the best positive
   rank-C block on the candidate group span. If `F` contains those
   packed rows and `R` is the residual with the current group removed,
   compute `G=FF^T=LL^T` and `M=FRF^T`. The fitted local loss, with
   constant `||R||²` removed, is the negative sum of squares of the
   largest C positive eigenvalues of `L⁻¹ M L⁻ᵀ`. A row substitution
   changes only one row and column of G and M; cached residual
   products avoid repeated dense multiplications. Rank-deficient
   trials are skipped, not scored by a heuristic. Full direct SVD
   profiling rechecks the winner of each group. Two opposite-order
   passes and three final refits are matched to a frozen geometry
   comparator. The unchanged word kernel then rechecks the integer
   geometry.

The synthetic tests independently verify every projected derivative
against centered differences, and verify exact candidate ranking against
the direct fitted-span SVD rather than a fixed-coefficient loss.

## Reproduction

Use the pinned FeMoCo replay environment and one OpenBLAS/OMP/Rayon
thread. Add the published R18 low-rank, R21 decoder, R24 wide and
multi-group, R25 geometry, and R26 profile helper directories to
`PYTHONPATH`. No organizer code is changed. The physical prep output
is an input to separate one-body transfer and exact word/circuit audit.

```sh
python test_profile_r27.py
python "$R26_PROFILE/wave_profile.py" "$S14" "$R26_INTEGRATED" "$OUT/base" \
    --steps 85 --power .40 --span 7 --arms frozen metric
python profile_r27.py "$S14" "$R26_INTEGRATED" "$OUT/anneal" \
    --steps 85 --power .40 --span 7
python profile_neighbors.py "$S14" "$BEST_SAME_SEED" "$OUT/neighbors" --passes 2
python "$R26_PROFILE/normalize_light.py" "$OUT/neighbors/exact.npz" \
    "$OUT/neighbors/receipt.json" exact "$OUT/physical"
# Separately optimized exact raw long-reverse seed, with a new frozen control.
python profile_neighbors.py "$S14" "$LONG_REVERSE_RAW" "$OUT/stack" --passes 1
python "$R26_PROFILE/normalize_light.py" "$OUT/stack/exact.npz" \
    "$OUT/stack/receipt.json" exact "$OUT/stack-physical"
```

## Results (same-seed continuation)

| Arm | Exact E2 (Ha) | Relaxed fixed-span floor (Ha) | Held-one-body ANGLE T/pass |
|---|---:|---:|---:|
| R26 integrated input | 0.177666384 | 0.065115027 | 9,248 |
| Frozen words, matched final refits | 0.177230792 | 0.065115027 | 9,248 |
| 85-step legacy continuation | **0.160851475** | 0.058280996 | 9,304 |
| Projected metric and staged proposals | 0.161331009 | 0.059013921 | 9,289 |

The continuation reduces E2 by **9.24%** versus the matched refit and
**9.46%** versus the input. The **0.058281 Ha** relaxed span floor still
exceeds the **0.020 Ha** gate; no refit supported only on these feature
rays can cross it.

The projected metric and staged proposals were **0.30% worse** in exact
E2 than the legacy continuation while reducing the held-one-body circuit
price by 15 T/pass. Both arms tried 22 distinct exact proposals per group.
The staged method changed 65,805 words over 28 accepted groups; the
continuation changed 67,507 over 33. Projected normal motion carried
87.01% of the full ray-derivative energy on average across groups.
No independent test separates the metric change from the annealing
schedule and proposal partition. The exact-neighbor pass starts from
the lower-E2 legacy continuation, not the staged arm.

Physical preparation of the continuation gives effective normalization
52.233197, native gap 4.123161 Ha, prepared E1 0.102647 Ha, and
unchanged E2 0.160851475 Ha. Reorienting the channel factors changes the
material Gram by 1.03e−14 Ha and the one-body contraction by 6.10e−14 Ha.
The normalized table's static cost is 9,296 forward T/pass (25,571
total T, scored Q391, peak ANGLE Q120) and **522.241M** conditional
pre-rejection product. Neither chemistry gate passes this unpolished
archive. Independent exact emitted LOOKUP and E1 polishing are tracked
separately.

Receipts: [continuation and matched frozen geometry](continuation-receipt.json),
[projected metric and staged proposals](anneal-receipt.json), and
[physical normalization](continuation-normalization.json).

## Exact neighbor result

On the better R27 continuation, two local neighbor passes produced
**0.154626260 Ha** versus **0.160374300 Ha** in the matched frozen
geometry control, a **3.58%** improvement. The optimizer proposed
46,728 legal one-row word substitutions, accepted 3,053 row updates
(4,811 changed words across both passes), and independently rechecked
each group winner with tall SVD. The relaxed fixed-span floor is
**0.056882718 Ha**, so chemistry still fails. Static held-one-body
pricing is **9,303 T/pass** versus **9,304** frozen. This independent
arm does not outperform the separately tested long reverse continuation
(0.151444902 Ha); the nearest-neighbor method should be assessed
incrementally on that stronger starting fit.

Physical prep of the independent arm holds the same E2 at E1
0.102165291 Ha, effective normalization 52.565564 and a native gap
4.187921 Ha. Static normalized ANGLE pricing is 9,295 T/pass; the
525.523M product is conditional.

[Exact neighbor comparison](neighbors-receipt.json) and
[physical normalization](neighbors-normalization.json).

## One-pass stack on the stronger reverse fit

Independently stack a single exact b7 neighbor pass onto the long
reverse fit (raw seed SHA
`d61d79069f55b6485cfaa8d8a6b169a19c0eb533368cef4f799d768aa9872478`).
That fit starts at E2 0.151444902 Ha. Under matched
frozen geometry and final refits it reaches **0.151120968 Ha**.
The mutable pass reaches **0.147566154 Ha**, a **2.35%**
incremental reduction against frozen, and **16.94%**
below the round's original R26 seed. It proposes
23,364 local substitutions and accepts
1,476 row changes (2,413
word switches). The static held-one-body circuit price is unchanged
at **9,333 T/pass**. The fixed-span
floor is **0.054086623 Ha**, still above 0.020 Ha.

Physical prep of the stack holds E2 at 0.147566154 Ha
and gives unpolished E1 0.102812598 Ha, effective normalization
52.533421, and native gap 4.178010 Ha.
Static normalized pricing is 9,324 T/pass (25,627
total T, scored Q391, peak ANGLE Q120) and
**526.393M** conditional
pre-rejection product. No full chemistry pass is claimed.

[Stacked comparison](stack-receipt.json) and
[physical normalization](stack-normalization.json).

## Optional profile-kernel implementation

`fast_profile.py` replaces the tall SVD in the established profile
with Cholesky compression on well-conditioned groups and falls back
to exactly the former SVD for rank deficiency or poor conditioning.
Synthetic checks cover objective, analytic gradient, and the reconstructed
molecular Gram; no FeMoCo elapsed-time result is claimed for this
optional kernel, which was not used for the results above. The
included `bench_fast_profile.py` can compare interleaved local-kernel
timings on the same held group.

## Future widening test (not a measured FeMoCo result)

R33/B60 would preserve the row-register width while adding 33 legal
feature rays. Its 2,056 ANGLE addresses cross 2,048, so price a fresh
compiled table rather than trusting an address-count projection.
For initialization, select new rays from the current channel's
residual action orthogonal to its current feature span, quantize to
the b7 tree, and compare the true refitted rank-C loss.

An append-only design is insufficient as a stand-alone chemistry
route: the round's separately computed quota needs at least 108
unrestricted added directions if the R26 inherited span is fixed.
Keep all old **and** new word rows mutable in the B60 follow-on.
Isolate width from optimizer schedule by comparing B59 and B60 with
the same physical profile budget, an append-only diagnostic between
them, and matching frozen geometry/refit controls.
