# Round 14: six-bit spectral geodesics on actual fitted FeMoCo words

Start at the Round 13 [completion-first released fit](../../round13/sixbit/SIXTH_BIT_UNLOCK.md),
R27/B23/C12, 2.936465922 Ha, not the zero-sixth-bit embedding. Retain the
existing one-body words and shared template bits 1–3. Both the unpaired
sixth bit and the paired high branch can change where permitted.

For each group, remove its rank-12 PSD contribution and construct a bank
from the 13 largest residual modes, their physical rank-one spectral
approximations, and incumbent orbitals. Rather than starting every row
at a distant spectral endpoint, sample 20%, 50%, and 100% along the
shortest real-orbital geodesic from the incumbent row toward each atom.
Choose the target sign to keep the angle acute, which is an exact
rank-one gauge (the tensor atom is unchanged). Re-encode in the native
six-bit chart, project to the slot template and carry the old word where
symbolic support proves the new rotation is inactive. Choose one atom
per slot using the R11 squared Frobenius marginal in the positive
spectral sketch.

The stationary arm keeps exactly the same published words and follows
the same two cyclic PSD sweeps (forward, then backward). The
endpoint-only arm uses the same residual eigensolver budget, slot
traversal, tensor scoring, compiler budget and matrix dimensions, but
fills the three nominal fractions with copies of the endpoint. Thus
row counts and spectral modes match; the number of unique chart
proposals need not match. Building either geometric candidate does not
by itself update the incumbent. A full-group replacement is tested
against the exact optimal same-words PSD fit; on budget failure,
multi-window updates can be split at the 64-address boundaries.
Accept only improving transactions whose **actual** lookup count is
within the stated J7 or J8 ceiling (1,282 or 1,237 forward Toffolis per
pass respectively at the hypothetical lambda=52, Qangle <=128).
A geometry arm's one-body words are byte-identical to the input.
All final E2 values are evaluated by the official word-only evaluator
and cross-checked against the packed residual. This is not a full
official score: the compact chemistry error is still over 144x the
0.020 Ha bound.

## Reproduce

Use the unchanged fixed FeMoCo target from the [R13 recipe](../../round13/sixbit/SIXTH_BIT_UNLOCK.md),
including its hydrated FCIDUMP, and its completion-first `released.npz`
as `R13_ACTUAL`. Add the Round 10 geometry, Round 11 orbital, Round 12
frontier, and Round 13 sixth-bit directories to that recipe's Python path.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R="$P/research"
export PYTHONPATH="$R/round10/geometry:$R/round11/orbital:$R/round12/frontier:$R/round13/sixbit:$PYTHONPATH"
python "$R/round14/geometry/geodesic.py" --test
mkdir -p "$OUT"
for arm in weights endpoint paths; do
  python "$R/round14/geometry/geodesic.py" --source "$S14" --archive "$R13_ACTUAL" \
    --out "$OUT/$arm" --arm "$arm" --check
done
```

The `--check` run compares each emitted circuit's measured static
Toffoli and width counts with the guarded estimate and exercises
dirty XOR and undo on every padded address.

## Results and exact composition

| Arm | Official word E2 (Ha) | J7 forward T / Qangle | J8 forward T / Qangle |
|---|---:|---:|---:|
| Original R13 released | 2.93646592230768 | 1242 / 122 | 1087 / 128 |
| [Same-words PSD](weights-receipt.json) | 2.92626148966851 | 1242 / 122 | 1087 / 128 |
| [Native endpoints](endpoint-receipt.json) | 2.89804075376546 | 1334 / 122 | 1236 / 128 |
| [Native geodesic](paths-receipt.json) | **2.88291701010227** | 1311 / 122 | 1205 / 128 |
| [Same geodesic + inactive completion](recompleted-receipt.json) | **2.88291701010227** | 1225 / 122 | **1171 / 128** |

Geodesics lowered E2 **1.48%** against matched weights and **0.52%**
against endpoints while emitting 31 fewer J8 Toffolis than endpoints.
Both geometric runs accepted five group transactions. Two path moves
modified only one address window; 36 improving path offers failed the
compiler caps (24 for endpoints). The final paths table used 118 more T
than weights-only before recompletion; the remaining difference is 84 T.

Run the Round 13 [actual-six-bit completion](../../round13/composition/README.md)
on `$OUT/paths/diagnostic.npz`:

```bash
python "$R/round13/composition/complete_after_unlock.py" \
  "$OUT/paths/diagnostic.npz" "$OUT/recompleted" --sweeps 5 --checks 16
```

Recompletion derives symbolic support on **all six actual bits** then
only edits the inactive high branch. The transformed words preserve the
sixth-bit pattern, all decoded orbitals and official E2. J8 falls
**1205→1171**, leaving **66 T** of the lambda=52 scenario allowance.
Retargeting separately for J7 gives **1311→1225**, recovering that
layout under its 1282 T cap. The lower scenario proxy among recompleted
layouts selects J8. The archive's exact E2 is still 2.883 Ha, not
evidence of a qualifying chemical fit or a full 30x score. All four
selected emitted J8 variants independently pass **81,920** dirty XOR /
undo applications each: [weights](weights-dirty.log),
[endpoint](endpoint-dirty.log), [paths](paths-dirty.log),
[recompleted](recompleted-dirty.log).
