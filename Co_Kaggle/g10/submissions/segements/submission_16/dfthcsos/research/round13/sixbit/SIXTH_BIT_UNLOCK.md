# Round 13: use the C=12 lookup headroom to release the sixth angle bit

This is a fixed FeMoCo76o113e compact diagnostic. It does not alter
FCIDUMP, shifts, the chart or official verifier and does not provide a
full verified score.

The starting point is the Round 12 finite-polished R27/B23/C16 b5
archive at 3.1143441454 Ha. Truncate each weight matrix in its physical
(W^mathsf{T} F) singular basis to C=12 as in Round 12. The two
arms then start with identical angles, weights and residual: multiply
the b5 words by two, append a zero LSB, and confirm the decoded orbital
vectors are bit-exact. Both arms freeze one-body words and every original
five-bit angle bit. The only possible change is an additional
half-original-grid tick on a two-body angle; toggling this new bit down
undoes that displacement. This is not unconstrained bidirectional b6
polishing.

Each round begins with the same full PSD refit sweep in both arms. At its
snapshot, group angular derivatives screen 64-address windows and
individual Givens chart columns, selecting up to 10 improving rows in
one window for each move. That screen costs one gradient per group.
Top 20 provisional moves are checked sequentially against the current
molecular residual. A move refits the same touched groups twice: with
and without the proposed word changes. The compiler counts are computed
exactly for the quotient-rebased J7 and J8 L6 layouts on every chemically
improving proposal. Promotion requires strictly lower E2 than both the
stationary refit and over-all incumbent, and the assumed λ=52 scenario
ceiling in at least one layout, with ≤128 peak ANGLE qubits. The
matched weight-only comparison follows the identical accepted group
visit sequence without releasing any words. No low-address bit is made
free by changing verifier semantics.

Each final table's official E2 is independently checked against direct
two-body residual. The chosen compiler is actually emitted; static
counts must agree with the exact guard. The two final circuit sets
are separately simulated over all padded addresses, four randomized
incoming words, forward and undo. Diagnostic E1 is not relevant with
the one-body archive frozen at the original angles.

## Reproduce

Select the finite-polished Round 12 archive from
[its recipe](../../round12/compose/FINITE_AFTER_MARGINAL.md) as
`FINITE`, unchanged official S14 and hydrated FCIDUMP as in that
recipe, and a fresh output directory. Inherit that recipe's Python path,
add the Round 12 rank and Round 10 arch directories.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R="$P/research"
export PYTHONPATH="$R/round12/rank:$R/round10/arch:$R/round9/template:$PYTHONPATH"
python "$R/round13/sixbit/test_unlock_sixth.py"
python "$R/round13/sixbit/unlock_sixth.py" "$S14" "$FINITE" "$OUT" --check
```

## Result on the directly embedded R12 finite archive

| Arm | Official word E2 (Ha) | Exact J7 T / Q | Exact J8 T / Q |
|---|---:|---:|---:|
| Matched weight-only, all new bits zero | 3.095697307 | 1,220 / 122 | 1,165 / 128 |
| Molecularly ranked sixth-bit release | **2.955411511** | 1,239 / 122 | **1,185 / 128** |

The released arm lowered matched E2 **4.53%**, at the cost of 20
additional forward Toffolis per ANGLE pass in the selected J8 layout.
From 60 screened transactions, 21 passed the strict exact chemistry
test; none of those hit the resource guard. The final set has 184
active sixth-bit positions, with all original angle bits unchanged.
J8 stays 52 T/pass below the cap of 1,237, and J7 stays 43 T/pass below
its cap of 1,282. The scenario assumptions and exact per-batch emitted
counts are recorded in [the receipt](main-receipt.json).
Both winners at their selected J8 layouts passed
[81,920 independent dirty-word/padding/undo applications each](main-exact.log).

Despite the improvement, E2 is still 148× above the 0.020 Ha gate.
This is evidence that unlocking the new bit can help under the resource
budget, not that these fits pass chemistry or score near 30×.

## Completion before release

The [inactive-angle encoding lane](../encoding/README.md) generated
a molecularly equivalent zero-LSB b6 archive, called `NATIVE_J8` here,
with more J8 headroom. It still carried the original C=16 chemistry
weights; this experiment applies the same C=12 truncation and matched
refit controls before releasing any bits. The seed word table
is different, but the high five bits and one-body angles of that seed
remain fixed during the run.

```bash
python "$R/round13/sixbit/unlock_sixth.py" "$S14" "$NATIVE_J8" "$OUT_COMPLETE_FIRST" \
  --rounds 2 --limit 30 --edits 16 --check
```

With a bigger per-move mask and only two refit sweeps, the exact results
are **2.936465922 Ha / 1,087 T** versus its matched frozen-sixth-bit
**3.096464425 Ha / 1,065 T** at J8/Q128. This is a **5.17%** matched E2
gain; exactly 21 moves activated 313 bits, with 150 T/pass of scenario
headroom after the release. The released λ=52 scenario proxy is
105.895M. Both J8 tables passed 81,920 exact dirty-word/padding applications. This directly composes both methods on the same fit. The
proposal schedule differs from the direct embedding above, so this is
**not** an ordering-only comparison and does not isolate a causal
effect of completion-first on chemistry. No official score is inferred.
[Receipt](completion-first-receipt.json) · [Exact lookup logs](completion-first-exact.log).
