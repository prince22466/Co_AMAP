# Round 02: repair width, row ordering, and compact shapes

The [11.801× exact reference](../round01/README.md) remains the best passing candidate. These tests are diagnostics, not valid new scores.

- **Clean-shadow repair:** Independently recomputing the needed address products instead of reading them from the incoming word restored XOR, phase, scratch, and address correctness on the independent test. But the widest lookup now uses **133 qubits**, beyond the 128 limit. The unchanged official verifier rejected it. [Width rejection](receipts/clean-shadow-official.json) · [Arbitrary-word checks](receipts/clean-shadow-arbitrary-word.json) · [Gate counts](receipts/clean-shadow-gates.txt). The additional clean state must be eliminated before scoring. Even at 128 qubits, this gate count alone would still miss 15×.
- **Physical row-order ablation:** Permute basis vectors and their matching coefficients only within the original physical group, restricting permutations to addresses with the same low-four-bit residue. Across 26 dominant-orbital, principal-component, and random-projection orderings, the quotient compiler's lookup gate count proxy rose from **4,280 to 4,800 per pass**. The unchanged control matches the emitted reference. [Counts](receipts/permutation-study.json). No reordered candidate was scored.
- **Compact chemistry resource envelope:** With unchanged angle cost and normalization as a hypothetical control, (R, B, C)=(72,16,6) has room for **16.49×** (354 scored qubits, 3,703 non-lookup Toffolis). But splitting the current physical groups into small blocks and fully refitting their PSD covariance achieved no better than **3.084 Ha** two-body error (target ≤ **0.020 Ha**). Even allowing all 16 channels per group in the same experiment only improved that to 3.0839 Ha. These are achieved errors, not a proof against new orbitals or other groupings. [Resource screen and fit receipts](receipts/compact-shape.json).

The priority is clean-work lifetime reuse or a different exact lookup; changing the physical grouping without relearning its dictionary is not a viable shortcut in these tests.

## Reproduce

Use the [Round 01 environment](../round01/README.md#reproduce-from-the-repository-root) and variables. With that environment still active, from the repository root:

```bash
R2="$S21/research/round02"
T=$(mktemp -d)
python "$R2/clean_shadow.py" --candidate "$S21" --out "$T/clean-shadow"
python "$R/check_angle_xor.py" "$T/clean-shadow" --basis
python "$PKG/dfthcsos/verify.py" "$T/clean-shadow" # expected width rejection
python "$R2/permutations.py" "$S21/submission.npz" "$T/permutations"
python "$R2/compact_shape.py" "$S21/submission.npz" "$T/compact-shape.json"
```
