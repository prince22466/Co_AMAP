# Round 5: exact replay of partial banks and compact experiments

Same FeMoCo76o113e target, original official verifier, and fixed symmetry shifts.
The 30× threshold is **111,853,319.61** against Submission 14 cost
**3,355,599,588.32**. Diagnostics, surrogate circuit resource counts, and
word-only chemistry do not establish an official verifier score.

## Verified outcome

| Fully verified local arm | Cost | Ratio vs S14 | E2 (mHa) |
|---|---:|---:|---:|
| Round 4 best, eight full planes | 1,836,570,031.19 | 1.827101× | 19.999627 |
| Eight full + 12 partial banks | 1,835,812,725.97 | 1.827855× | 19.919550 |
| **Nine full + 12 partial banks** | **1,833,429,126.16** | **1.830231×** | **19.963880** |

Both new arms passed all **254,464** shots, with J=5, 681 scored qubits,
and peak ANGLE width 126. Adding the ninth full plane saved another 32
forward Toffolis. The best costs **0.171% less** than the round-4 best
and retains 0.036120 mHa of two-body margin (about **97×** the prior
margin). It compressed the lookup, not molecular rank. Its cost still
exceeds the 30× threshold by **16.39×**.

[Best full receipt](receipts/ninth-official.json) ·
[Frozen input manifest](receipts/ninth-manifest.json) ·
[Exhaustive ninth-plane word check](precision/ninth-truth.log) ·
[Partial-only receipt](receipts/partial-bank-official.json).

## Higher-resource, 10-bit C28 track

Round 4's eight complete separable bit planes had very little numerical slack.
The Round 4 partial-bank replay instead constrains only selected banks on
12 *different* low bits, preserves the eight old complete planes, and checks
the true FeMoCo word metrics. The partial-bank algorithm and exact incoming
archive are already pinned by the [Round 4 code](../round4/precision/partial_bank.py)
and [word receipt](../round4/precision/partial-bank.log).

Rebuild and verify from the regenerated **exact frozen** `parity-8-PASS.npz`
(sign-mapped words as exported). The partial-bank experiment is deliberately
pinned to the recorded byte digest; a different floating-point rebuild is
not the same artifact.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# P = this submission's dfthcsos directory
# V = official competition package parent; TMP = fresh output directory
R4="$P/research/round4"
export PYTHONPATH="$P:$P/research:$V"
python "$R4/precision/partial_bank.py" "$PARITY8" \
    "$R4/precision/parity-word-receipts.json" "$TMP/partial-word.npz"
python "$R4/precision/prefix_dfs.py" "$TMP/partial-word.npz" "$TMP/partial" \
    --brot 10 --batch-size 5 --low-width 6 --bank-bits 5 --compress-output
python "$P/check_words.py" "$TMP/partial"
python -m dfthcsos.verify "$TMP/partial"
```

Local-generated archives and circuits remain untracked. See
[artifact manifest](receipts/partial-bank-manifest.json),
[emitted circuit counts](precision/partial-counts.log) and
[exhaustive word check](precision/partial-truth.log).

To reproduce the ninth full parity-plane search from the pinned partial-bank
word output, follow the [lookup experiment](look/LOOKUP_R5.md).
The [finite search receipt](look/ninth.log) records all eighteen proposals.
Use the same J5 DFS flags, exact word check and unchanged default verifier
above on the search's chosen `ninth-pass.npz`.

## Compact research tracks

These shape and fit comparisons are not eligible submission candidates.

* **Native early relocation (R24/B25/C18).** On matched early starts,
  six-bit relocation beat four sweeps of the old lattice (1.824599 vs
  1.901354 Ha), but eight lattice sweeps closed that lead (1.815682 Ha).
  After matching the 350 continuous training steps and four native
  polishing sweeps, the relocation start improved both precisions:
  b6 **0.845657 vs 0.856290 Ha**; b8 **0.501241 vs 0.508834 Ha**.
  The latter is a 1.49% relative E2 improvement but still 25× the
  0.020 Ha cap. Because the relocation sweep does more work, this
  does not establish an equal-runtime advantage.
* **Selecting an entire group by exact coupled gain.** In the b6
  R24 experiment the off-block-aware criterion improved the first
  pass (3.9615 vs 4.3206 Ha), then lost after the second (2.7655 vs
  2.6434 Ha). A matched trace-only extension did not change the
  base archive. Even discarding group restrictions on the selected
  union of atoms gives error floors 0.8534 vs 0.7877 Ha (coupling vs
  base). The evidence points to weak atom support in this initializer,
  not to a stage that a larger weight refit can fix.
  [Code and method](geometry/RESIDUAL_GROUP.md) ·
  [unchanged word diagnostics](geometry/official-words.json).
* **Measured circuit headroom on actual compact diagnostic words.**
  Build the surrogate one-body words from the zero-offset native
  factors, apply an exact sign gauge, compile actual complete tables,
  and compare ANGLE T to the allowable number at λ_eff=52. These
  are genuine resource counts for fixed diagnostic words, not
  submission scores. Best tested exact DFS options in these rows
  all used J=7.

| Shape | Bits | E2 (Ha), word-only | Forward T actual | T allowed at λ=52 |
|---|---:|---:|---:|---:|
| R24/B25/C18 | 5 | 1.688263 | 2,596 | 1,344 |
| R24/B25/C18 | 6 | 1.158250 | 3,058 | 1,140 |
| R18/B30/C24 | 5 | 1.781361 | 2,288 | 1,334 |
| R18/B30/C24 | 6 | 1.192034 | 2,673 | 1,130 |

The fixed tables would require λ_eff ≤31.16–39.21 to hit the target,
below the fixed system's physical bound. That rules out these
table/compiler combinations, not their R/B/C shapes with redesigned
chemistry and more compressible layouts. [Counts and limits](budget/lookup.json).

For the frozen R24/b6 incumbent, roughly half the squared residual lies
on the negative eigenspace. Adding even an unlimited PSD correction
cannot reduce E2 below **0.818879 Ha** without moving or reducing
incumbent terms. This is a fixed-incumbent bound, not a proof against
the shape. A real redesign must modify old groups jointly with new ones
and give the lookup compiler words unlike the enumerated diagnostic
tables. [One-group residual analysis](budget/one-group.json).

Next paired experiment: R27/B23/C16 against R24/B25/C18 under the same
physical fitting schedule, with an explicit 1,250-T/forward lookup ceiling.
At λ_eff=52 and J3 it has allowances of 1,516 (b5) and 1,340 (b6) under
the modeled register assumptions, but no proof of chemistry feasibility or
of attaining the 1,250-T lookup. Optimize the whole grouped fit while
measuring lookup complexity, rather than adding PSD terms to a frozen fit.
[Shape scenarios](budget/shape-bridge.json).
