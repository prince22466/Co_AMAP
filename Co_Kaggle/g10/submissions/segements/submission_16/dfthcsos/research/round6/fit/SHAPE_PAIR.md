# Round 6 matched R27 versus R24 FeMoCo shape test

Both arms have 432 total channel slots. R27/B23/C16 trades wider
individual groups for more groups and 621 instead of 600 represented
orbital rows. A Round 5 synthetic 1,250-forward-Toffoli assumption
motivated R27; it is not an empirically attained lookup cost.

## Exact paired protocol

- Pin the original FeMoCo76o113e FCIDUMP and fixed shift as read by the
  untouched official word verifier. Start on exactly the S14 Givens chart.
- At native b6 build both dictionaries with the same linked-diagonal/cross
  greedy first pass and one replacement pass (seed 839).
- Optimize both continuously for 200 L-BFGS iterations using the same
  rank-440 projected objective. Compare exact residuals, not just the
  projected loss.
- Cross-round the same continuous checkpoints to bits 5, 6, and 8. Refit
  coefficients exactly in one sweep on each fixed dictionary. Separately
  apply the established four-sweep integer continuation from each
  continuous checkpoint at b6.
- Confirm the exact original evaluator's **E2** on every reported
  discrete endpoint. The compact diagnostic's one-body table and offsets
  are illustrative. No circuit is scored.

The two arms share an iteration budget, not necessarily wall-clock time.
The different shapes naturally start in different basins. One seed per
arm cannot establish all possible R27 configurations are inferior.

## Reproduce

Set absolute paths. `P` points to S16's `dfthcsos` folder, `V` to the official package parent,
`S14` to the unchanged S14 factorization NPZ, and `TMP` to a new directory.
Use Python 3.12.16, NumPy 2.5.5, SciPy 1.17.0, Kickmix 1.0.0, with
the official FCIDUMP hydrated and hash-checked. The simulator inputs,
shifts and evaluator are unchanged.

```bash
R2="$P/research/round2"
R3="$P/research/round3"
R4="$P/research/round4"
F="$P/research/round6/fit"
bash "$F/run_shape_pair.sh" "$S14" "$R3/fit" "$R2/recipe/packed_fit.py" \
    "$R4/budget/precision_compare.py" "$V" "$TMP/pair" 200
python "$F/shape_pair_receipt.py" "$TMP/pair" "$TMP/matched-shape.json"
```

The generated NPZs are not tracked. [Machine-readable comparison](matched-shape.json).

## Results (E2 in Ha)

| Stage | R24/B25/C18 | R27/B23/C16 |
|---|---:|---:|
| Native b6 greedy start | 2.643388 | 2.848601 |
| Continuous 200 iterations (before rounding) | 0.607839 | 0.720571 |
| b5 + one fixed-word coefficient sweep | 1.569967 | 1.648431 |
| b6 + one fixed-word coefficient sweep | 0.989781 | 1.065584 |
| b8 + one fixed-word coefficient sweep | 0.641576 | 0.749585 |
| b6 + four native polish sweeps | 0.942016 | 1.017323 |

The extra 21 orbital rows do not compensate for the narrower per-group
span in these matched runs. The R27 shape is 18.5% worse in the continuous
comparison and 8.0% worse at the native endpoint, which remains 50.9×
above 0.020 Ha. None of the discrete endpoints comes close to acceptance.
These are not a full score or proof of a universal shape limit.

A paired signed, rank-relaxed coefficient witness on the two final b6
dictionaries gives floors of **0.934299** and **1.005157** Ha (R24 and R27).
That leaves at most 0.82% and 1.20% error reduction from refitting only
coefficients in these specific groups. The floors if we ignore grouping
are **0.632114** and **0.644176** Ha, closer together but still far above
the gate. These are floating-point witnesses and not interval
certificates. Changing the shapes alone or adding extra coefficient
sweeps does not address the missing orbital spans in these fitted
instances.

The `ii|jj + ii|jk` pair topologies account for 59.3% of the *increase*
in squared residual from R24 to R27 despite their shares remaining
similar (71.4% and 69.6%). This points to testing initializers directly
against linked diagonal and off-diagonal terms rather than only adding
rows or refitting coefficients. See [witnesses](fixed-dictionary.jsonl)
and [topology decomposition](topology.json).

To reproduce the supplemental witnesses and topology comparison, set
`G10` to the repository's `Co_Kaggle/g10`, `FCIDUMP` to the verified
integral archive, and use the same installed runtime (all paths except A and B absolute):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$R3/fit:$V${PYTHONPATH:+:$PYTHONPATH}"
cd "$TMP/pair"
A=r24-b25-c18/b6-native4/diagnostic_seed.npz
B=r27-b23-c16/b6-native4/diagnostic_seed.npz
python "$R3/budget/frozen_dictionary.py" --g10 "$G10" --fcidump "$FCIDUMP" "$A:6" "$B:6" \
    > "$TMP/fixed-dictionary.jsonl"
python "$R3/fit/orbital_pair_residual.py" --source "$S14" --out "$TMP/topology.json" "$A" "$B"
python "$F/shape_pair_receipt.py" "$TMP/pair" "$TMP/matched-shape-with-bounds.json" \
    --frozen "$TMP/fixed-dictionary.jsonl"
```
