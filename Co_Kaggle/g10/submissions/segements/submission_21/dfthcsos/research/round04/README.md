# Round 04: all four hard lookups rebuilt, 13.064×

**Best exact result: 13.063731919× over Submission 14.** Cost **256,863,782.05**, a **3.81%** reduction from [12.566×](../round03/README.md). The 15× cap remains **223,706,639.22**, so the next candidate needs a **12.91%** total cost reduction. These are local results for the DFTHC-SOS segment, not a Kaggle score.

- [Unchanged official verifier](receipts/high-cache-official.json): PASS, 78,016 shots, 13,534 total Toffolis, 405 scored qubits, maximum 128 qubits per lookup.
- [Independent arbitrary-word regression](receipts/high-cache-independent-xor.json): PASS, 54,855 address/word shots per circuit for all 15 circuits, reproducible seed 241. No word, address, scratch or phase mismatch.
- [Per-circuit build receipt](receipts/high-cache-circuits.json): the former 320-Toffoli fallbacks ANGLE_1, 5, 7 and 11 are now 253, 253, 255 and 251. The eleven other circuits are unchanged from Round 03. Lookup total falls from 3,824 to **3,556 per pass** (268 saved).

## Method

The four remaining lookups factor repeated address-derived Boolean functions over the 153 high-address values. The new implementation changes which linear combinations of those functions are stored as synthesis progresses. It evicts values that are not needed soon, and uses a checked phase correction to erase old clean values. It accumulates the same angle deltas as Round 03 without assuming anything about the incoming word. No change was made to the supplied FeMoCo data, chemistry coefficients, official verifier, or the meaning of the lookup.

At the current chemistry normalization and qubit count, 15× requires at most **2,682** lookup Toffolis per pass. The remaining gap is **874** per pass; further tiny changes to the four repaired lookups are not a plausible sole route to the target.

### Parallel chemistry lane

A projected matrix block gives a numerical lower bound on the error for each tested fixed partition of the S21 projector rows. It permits arbitrary signed, unlimited-rank covariance within each group, a relaxation of the admissible chemistry. The cross-block annihilation residual is exported as a numerical check; the calculation is not interval arithmetic. The disjoint covariance and covariance/orbital partitions for (18,63,23) yielded lower bounds of **42.06 and 51.22 mHa**. For (24,47,18) the two bounds were **96.46 and 46.08 mHa**. Three additional (18,63,23) layouts sharing 4, 8, or 16 projectors per original group still had lower bounds of **32.33, 52.83, and 43.26 mHa**. All seven tested layouts exceed the **20 mHa** cutoff. This rules out those fixed layouts, not other partitions or newly trained orbitals. [Numerical bounds and cut diagnostics](receipts/compact-partitions.json).

## Reproduce

Use the [Round 01 environment and variables](../round01/README.md#reproduce-from-the-repository-root). The two compilers below are co-located because the new cache compiler imports the checked extraction routine from the bank compiler.

```bash
R4="$S21/research/round04"
Q=$(mktemp -d)
B=$(mktemp -d)
H=$(mktemp -d)
python "$R/compile_xor.py" "$S21" "$Q"
python "$R4/compile_bank_repair.py" --candidate "$S21" --fallback "$Q" --out "$B"
python "$R4/compile_high_cache.py" --candidate "$S21" --fallback "$B" --out "$H"
python "$R/check_angle_xor.py" "$H" --basis --seed 241
python "$PKG/dfthcsos/verify.py" "$H"
python "$R4/compact_partition.py" --verifier "$PKG/dfthcsos" \
  --input "$S21/submission.npz" --output "$H/compact-partitions.json"
```

All circuits and the NPZ are rebuilt from the user-linked input locally; no inherited or derived binary is added here.
