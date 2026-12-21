# Round 6: parity-locked FeMoCo b10 chemistry repair

Scope: fixed 76-orbital FeMoCo, original angle tree, weights, shifts,
and scientific evaluator. C28/b10/J5. This is not a new compact fit or
a 30× resource route. Word chemistry and static compiler counts are
separate from the full local circuit replay.

## Design

1. Repair the Round 5 nine-complete / twelve-partial parity archive.
   Select exact trial batches from quadratic orbital residual gradients.
   Odd ticks are prohibited on every column participating in existing
   full or partial constraints; even ticks leave the entire table's
   parity invariant. Both are restricted to the existing sign gauge.
   The existing exact low-rank Gram update supplies E2; calculate H1
   from the same proposed delta, pair decoded one-body rows with ideal
   eigenvectors, and enforce the E1 chemistry cap. Recheck all lookup
   constraints when selecting a checkpoint and independently replay the
   unchanged word evaluator.
2. Holding physical two-body vectors fixed, explicitly polish the
   existing one-body integer words by the exact one-body spectral
   reconstruction residual. The same lock policy applies, and neither
   E2 nor effective normalization can change. This step avoids
   re-encoding arbitrary eigenvectors, which could break the lookup.
3. Search a tenth complete plane on two previously unlocked columns.
   Compare to the same search on the untouched nine-plane parent.
   Check the official word gates and exact active-bank cost before
   exporting a finalist. Existing partial and complete planes are never
   silently dropped.

The two-body-only step kept all existing constraints and 23,010 forward
Toffolis and lowered E2 from 19.963880 to 19.801759 mHa, while E1 rose
from 17.753080 to 19.898931 mHa. This shows why treating E1 and E2 as
independent after modifying the molecular words is not safe.

## Reproduce

From the repository, set `P` to S16 dfthcsos, `V` to the official package
parent, `R3`, `R4`, `R5`, `R6` to their corresponding research-round
directories. Ensure the official FCIDUMP is hydrated with the matching
digest. Set `NINTH` to the exact nine-plane round 5 archive, SHA-256
`270df9227862ab24509cfb9dd3b83023dbe5d0d03a4089b4fb54e0f16544ffef`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$P:$P/research:$R3/precision:$R4/precision:$R5/look:$R6/look:$V"
python "$R6/look/constraint_repair.py" "$NINTH" "$R5/look/ninth-word-receipt.json" \
    "$OUT/repair-pass.npz" --steps 44 --repair-steps 28 --cap .0199 > "$OUT/repair.log"
python "$R6/look/repair_h1.py" "$OUT/repair-pass.npz" "$OUT/repair.log" \
    "$OUT/coupled-pass.npz" > "$OUT/repair-h1.log"
tail -1 "$OUT/repair-h1.log" > "$OUT/coupled-word.json"
python "$R6/look/extend_plane.py" "$OUT/coupled-pass.npz" "$OUT/coupled-word.json" \
    "$OUT/tenth-pass.npz" --trials 1 > "$OUT/tenth.log"
python "$R6/look/extend_plane.py" "$NINTH" "$R5/look/ninth-word-receipt.json" \
    "$OUT/no-repair-tenth-pass.npz" --trials 12 > "$OUT/no-repair.log"
```

## Results

| Arm | E1 (mHa) | E2 (mHa) | ANGLE forward T | Static cost |
|---|---:|---:|---:|---:|
| Round 5 nine full / twelve partial | 17.753080 | 19.963880 | 23,010 | 1,833,429,126.16 |
| Parity-locked two-body repair | 19.898931 | 19.801759 | 23,010 | 1,833,390,792.59 |
| Coupled one- and two-body repair | 8.324554 | 19.801759 | 23,010 | 1,833,390,792.59 |
| Coupled repair then tenth full plane | 12.560320 | 19.861075 | 22,978 | 1,831,370,952.77 |

The untouched parent failed all 12 admissible proposals at the E2 screen;
the best exact predicted E2 was 20.021971 mHa. The repaired table passed
its first scored extension, choosing [54, 59] and altering 2,239 rows.
The objective was to find one qualifying extension, not prove optimality
within the larger neighborhood. Against Round 5 the fitted candidate
reduces static cost by **0.11226%** and improves E2 slack to 0.138925 mHa.
The E2 screen includes within-group cross terms, and both actual gates
are checked by the unchanged official molecular word evaluator. Only a
full circuit replay by the integrating lane can establish a new score.
