# Round 21: open missing residual couplings with new native orbital rows

This is a fixed-FeMoCo two-body diagnostic, not a full official score. Preserve the one-body words and Givens tree. Given the completed R20/B31/C15 core-preserving factorization, use the learned physical channels to pivot a core in each group. Only the non-core slots are eligible for a target-driven angle update. The original R20 cross-library pool is prohibited (both physical signs checked). This makes the proposals genuine new rounded orbitals, not redispatches or alternative dormant-angle encodings.

For retained-row basis Q and a candidate atom f, form z=f−QQᵀf. Rank quantized candidates by ||zᵀRQ||²/||z||² with R the packed residual excluding the old group. Unlike blindly selecting an orbital with a large diagonal projection, this scores a missing side of the residual **connected to the existing group**. In the complete comparison, supplement the small compression QᵀRQ by the normalized z direction, solve the exact PSD rank-c improvement and require it to beat solving the same group at the original words. Finally require the J8 exact static cost to fit the λeff=52 scenario, including both angle passes and fixed resource terms. Each group can accept at most one patch per visit.

All arms do the same visits with the same exact refit solver. The frozen control changes coefficients only. The randomized control uses the same slot mask cardinality, candidate-angle alphabet, shortlist width and exact filters, but uses seeded random shortlist priorities. Its shortlist is not forced to choose the same number of improving physical changes. One- and two-angle variants are separate budgets. Verify exact chemistry with the unmodified official word kernel and test emitted selected J8 circuits independently.

The synthetic test matches the enlarged compression's gain to a direct block re-fit for a fixture excited in multiple missing directions. The original source, all three R20 library inputs, checkpoints and outputs are pinned by SHA-256 in each JSON.

## Reproduce

Use the [R16 setup](../../round16/general/README.md) with Round 19 witness and Round 20 coupling directories on PYTHONPATH. Set LIBRARY to the three pinned b6 archives specified in the [R20 coupling recipe](../../round20/coupling/README.md). Set BASE to the [Round 20 combined archive](../../round20/continuation/README.md), or the exactly completed Core21 placement continued by five PSD sweeps as recorded in [the Round 21 continuation](../README.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
python residual_slots.py --test
python residual_slots.py "$S14" "$BASE" "$OUT/r20-guided" --library "${LIBRARY[@]}" --check
python residual_slots.py "$S14" "$BASE" "$OUT/r20-random" --library "${LIBRARY[@]}" --mode random
# Use the Core21 base for both guided and random below (or repeat guided on the R20 base).
python residual_slots.py "$S14" "$CORE21" "$OUT/core21-guided" --library "${LIBRARY[@]}" \
    --mode guided --edits 2 --core 23 --offers 16 --sweeps 2 --check
python residual_slots.py "$S14" "$CORE21" "$OUT/core21-random" --library "${LIBRARY[@]}" \
    --mode random --edits 2 --core 23 --offers 16 --sweeps 2 --check
python "$R/round16/general/native_completion.py" "$OUT/core21-guided/new.npz" \
    "$OUT/core21-guided-completed" --check --js 8
```

## Results

| Seed, designed move | Matched frozen E2 (Ha) | Random shortlist E2 (Ha) | Guided E2 (Ha) | Guided rank | J8 T/pass / ANGLE Q |
|---|---:|---:|---:|---:|---:|
| R20 Core24, one angle per move | 1.713916120 | 1.711669326 | **1.706506965** | 268 (frozen 262) | 1170 / 128 |
| R20 Core24, up to two angles; 23 pinned rows | 1.709977293 | not run | **1.682792064** | 274 (frozen 262) | 1235 / 128 |
| R21 Core21, up to two angles; 23 pinned rows | 1.648784584 | 1.639815610 | **1.627089231** | 249 (frozen 235) | 1226 / 128 |

The Core21 guided arm changed **32 distinct physical rows** across 19 of the 20 groups,
improving E2 by **1.32%** versus the matched frozen geometry and **0.78%** versus
the randomized shortlist. Rank goes up instead of falling; it is still below the
necessary rank 290 for the stated gate. Every guided arm above passed
81,920 dirty-input XOR and undo applications on the emitted J8 circuits. The
group-aware lower bound on the best main arm is still 1.170314 Ha; the
0.020 Ha gate is not close. The exact resources are conditional on hypothetical
normalization 52, not verified overall costs. The random arm's slightly lower
8-sweep witness does not mean it is a better realization: that witness is a
screen for fixed geometries, not a way to rank failed fits.

The limited-angle proposals are more useful than randomly selecting from the same
size search, but they are incremental. Continue adding genuine new generators
subject to an early support and lookup check; do not treat these results as
evidence that more iterations of the same words will meet the gate.

Native inactive-angle completion reduces the 1226-T guided branch to **1205 T/pass at Q128** without changing its chemistry. The emitted completed lookup passes the same 81,920 checks. At the λeff=52 scenario this is 109,996,224 units, below the cost cap but not a scored submission. See [the completion receipt](core21-guided-completion.json).

### Wider-angle follow-up

Allow two more XOR masks (16 and 24, i.e. larger exact changes), and 20
rather than 16 candidates per slot. The same two group sweeps on Core21 now
give **1.617674312 Ha** versus **1.648784584 Ha** frozen (1.89% lower), with
**34 changed rows across 18 groups**, rank 249, and a 1.142570 Ha fixed-group
witness. At J8 **1220 T/pass / Q128** the emitted lookup passed all 81,920
dirty, pad and undo checks. The scenario cost is 110,590,584 at λeff=52,
still not an official score. This is a broader search than the default
randomized arm, so comparisons to that random arm are not width matched.

```bash
python residual_slots.py "$S14" "$CORE21" "$OUT/core21-wide" --library "${LIBRARY[@]}" \
    --mode guided --edits 2 --core 23 --offers 20 --sweeps 2 --offsets 1 2 3 4 8 16 24 --check
```

Native completion on the wider arm preserves exactly the same word-kernel
E2 and cuts **1220→1174 T/pass at Q128**. The completed emitted lookup also
passes all 81,920 dirty checks. Its λeff=52 scenario is 108,767,880; actual
normalization is not established by this two-body test. See the [completion
receipt](core21-wide-completion.json). Reproduce with the same native
completion command above substituting `core21-wide/new.npz`.
