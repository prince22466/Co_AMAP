# Round 03: exact bank repair reaches 12.566×

**Best exact result: 12.566066× over Submission 14.** The full cost is **267,036,605.10**, down **6.09%** from the [11.801× exact reference](../round01/README.md). The 15× cost cap is 223,706,639.22; a further **16.23%** cost cut is still required. This is a segment-level research measurement, not a Kaggle result.

| Check | Result |
| --- | --- |
| [Unchanged official verifier](receipts/bank-repair-official.json) | PASS: all 78,016 shots, 405 scored qubits, maximum 128 qubits per lookup |
| [Independent arbitrary-word regression](receipts/bank-repair-independent-xor.json) | PASS: 54,855 address/word shots per circuit for all 15 circuits, with seed 241; phase, scratch, and address checks pass |
| [Second arbitrary-word seed](receipts/bank-repair-xor-seed173.json) | PASS: same pattern counts, seed 173 |
| [Per-circuit compilation record](receipts/bank-repair-circuits.json) | 3,824 lookup Toffolis per pass, down from 4,280; 14,070 Toffolis total |

## Why the repair fits

The [wide repair](../round02/README.md) recomputed the address-derived functions instead of borrowing the incoming words, but it needed up to 133 qubits. Here, ten lookups are extracted into dependency graphs and recompiled with clean nonlinear controls. The five stored products that would exceed the available scratch space are omitted. For the ten applicable circuits, their missing effect is confined to one or two groups of rows sharing the same four low address bits. The compiler calculates the exact residual against the published delta table, factors that residual, and XORs the correction into the output using the retained address-function basis. Then it uncomputes the scratch. The nonlinear part never uses the incoming word as an assumed value. ANGLE_0 already satisfied the independent test and is read from the pinned input; ANGLE_1, 5, 7 and 11 use the independently generated quotient fallback rather than the supplied versions.

The four fallback circuits still cost 320 Toffolis per pass each. Reducing them to 240 each would save 320 out of the **1,142** required to meet the fixed-chemistry target (≤2,682 per pass). A larger improvement must come from the rest of the lookup or from changing the feasible chemistry/prepare cost as well. A shape of (24,47,18) would have a hypothetical 15.485× score at the same normalization and lookup count; it has **not** passed chemistry or circuit testing. Don't read the hypothetical score as a candidate result.

## Reproduce

Use the [Round 01 environment and variables](../round01/README.md#reproduce-from-the-repository-root) from the repository root. Read only the pinned Submit 21 input and locally generated quotient family; no input or derived binaries are added here.

```bash
R3="$S21/research/round03"
Q=$(mktemp -d)
B=$(mktemp -d)
python "$R/compile_xor.py" "$S21" "$Q"
python "$R3/compile_bank_repair.py" --candidate "$S21" --fallback "$Q" --out "$B"
python "$R/check_angle_xor.py" "$B" --basis --seed 241
python "$PKG/dfthcsos/verify.py" "$B"
```
