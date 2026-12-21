# Round 6: exact lookup bridge on R27/B23/C16

An independent resource screen on original FeMoCo angle words confirms that
this alternative shape is not close to the 1,250 forward-Toffoli target. We
used the Round 6 matched 200-step fit plus offline word refit at both b5 and
b6, hydrated FeMoCo inputs, fixed official shifts and reference cost model.
All inputs are explicitly rejected chemistry diagnostics, not submissions.
Their two-body angle words are from the fit, their one-body angle words are
recomputed for the same diagnostic factors with zero native offsets, and
the usual lossless projector sign gauge is applied. The comparison's λ=52
is a stated scenario, not the diagnostic system's λ.

| Shape and bits | Exact word E2 (Ha) | Best sampled DFS J / ANGLE Q | Forward T/pass | Limit at λ=52 | Limit at λ floor |
|---|---:|---:|---:|---:|---:|
| R27/B23/C16 b5 | 1.648431 | 7 / 115 | 2,596 | 1,348 | 1,674 |
| R24/B25/C18 b5 | 1.569967 | 7 / 115 | 2,596 | 1,344 | 1,670 |
| R27/B23/C16 b6 | 1.065584 | 7 / 122 | 3,058 | 1,144 | 1,463 |
| R24/B25/C18 b6 | 0.989781 | 7 / 122 | 3,058 | 1,140 | 1,459 |
| R27/B23/C16 b6, four further native sweeps | 1.017323 | 7 / 122 | 3,058 | 1,144 | 1,463 |

For the first four, the exact Gray/DFS search sampled every J in 2–12 and
all width-fitting DFS low splits (≤6 low bits) and bank splits. One early
b6 A/B check used J=2–19; the native4 control used 3/5/7/9/11. As a T×Q
proxy, the lowest measured J=7 configurations miss 30× even at the
physical λ floor. Their actual emitter counts matched the static counts.
No full official verifier was run on these diagnostic circuits. This
rules out the observed word/compiler pairs, not all fits or compilers.

## Two exact compression controls

1. **Per-bank mixed ANF CNOT conjugations.** For each bank, first load
   original pure high terms. Then a greedy reversible CNOT basis change
   replaces an output column by its XOR with another only if the
   corresponding mixed ANF matrix would require fewer products after the
   pairing trick. Emit mixed terms and their corrections in the new
   basis, then invert the output transformation. This uses no additional
   qubits and leaves arbitrary dirty targets correct. Tiny test tables
   pass XOR, padding, reverse and phase/workspace checks. On early R27/
   R24 b6 it saves zero at the cheapest J7/L6/unbanked layout; up to six
   at tested, much costlier layouts.
2. **Physically equivalent order inside each group.** Apply the same
   permutation to a group's orbitals, weights and word rows. This
   preserves each channel contraction (checked directly). Compare
   original, a seeded random permutation, dominant orbital sort, word
   lexicographic sort and an angle-word Hamming-nearest path. No tested
   ordering lowered the best J7 cost for the two early b6 tables or the
   two R27 post-200 b5/b6 grids.

The reason to try a compiler-aware fit rather than a larger local search
is visible in the exact measured rank histogram: after lossless sign
gauge and output dependencies, **all 308 live b5 and all 385 live b6
output matrices have mixed rank 11** at J7/L6/unbanked. Each takes six
mixed-lookup Toffolis. This layout spends 748 T on cached monomials,
leaving 502 for mixed terms in the 1,250 scenario, or an average of at
most 1.63 and 1.30 per currently live output. The tested permutations
and output-basis changes did not dent that plateau. These are counts
for these fixed layouts, not lower bounds on all exact circuits.

## Reproduce

Use the paired Round 6 fit to generate the original starts, rounded
b5/b6 files and final native4 files. As usual hydrate the exact official
FeMoCo FCIDUMP. Set `P` to S16 dfthcsos, `G10` to Co_Kaggle/g10,
`V` to the official package parent, `FIT` to the paired fit output,
and `BUDGET` to this directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R3="$P/research/round3"; R4="$P/research/round4"; R5="$P/research/round5"
export PYTHONPATH="$BUDGET:$R3/fit:$R3/budget:$R4/budget:$R4/precision:$R5/budget:$P:$P/research:$V"
E27="$FIT/r27-b23-c16/start/diagnostic_seed.npz"
E24="$FIT/r24-b25-c18/start/diagnostic_seed.npz"
B527="$FIT/r27-b23-c16/rounded/r27-b23-c16-p5.npz"
B627="$FIT/r27-b23-c16/rounded/r27-b23-c16-p6.npz"
B524="$FIT/r24-b25-c18/rounded/r24-b25-c18-p5.npz"
B624="$FIT/r24-b25-c18/rounded/r24-b25-c18-p6.npz"
python "$BUDGET/local_probe.py" --selftest --g10 "$G10" --cases "$E27" "$E24" --out local.json
python "$BUDGET/row_order.py" --g10 "$G10" --cases "$B527" "$B627" --out order.json
python "$BUDGET/rank_profile.py" --g10 "$G10" --cases "$B527" "$B627" --out profile.json
python "$R5/budget/compact_lookup_frontier.py" --g10 "$G10" --cases "$B527" "$B524" "$B627" "$B624" \
    --J 2 3 4 5 6 7 8 9 10 11 12 --out exact.json
```
