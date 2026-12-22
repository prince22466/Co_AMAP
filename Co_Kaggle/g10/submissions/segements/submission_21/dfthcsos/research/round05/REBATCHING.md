# Fixed-chemistry re-batching screen

Scope: unchanged Submission 21 FeMoCo factorization, angle order, and 7-bit
angle words; only the number of words, J, per ANGLE circuit changes. The
pinned S21 verifier receipt gives lambda_eff=46.86209255305696 and the S14
official reference cost is 3,355,599,588.3155365.

The official scoring functions give a fixed 6,422 Toffolis for PREPARE/Givens,
83 heuristic persistent qubits and 287 shared temporary qubits for S21. The
129th circuit wire is forbidden. There are 11 address qubits and 7J persistent
word qubits, so a circuit may use at most 117−7J clean work qubits and J can be
1 through 16. The 287 heuristic workspace always dominates the allowed circuit
workspace, giving scored Q=370+7J. If T is the ANGLE lookup Toffoli-like count
for one pass, the 15× requirement is

    lambda_eff (6422 + 2T) (370 + 7J) ≤ S14_cost / 15.

The table reports the resulting integral T budget and, for the existing
full-cache quotient compiler, an exact count obtained from the GF(2)
interaction matrices. For each of the ten low/high splits we compute the
full-cache width, reject layouts that violate the 128-qubit cap, then count
cache monomials plus the sum of ceiling(interaction-rank/2) for independent
output directions. The original source word register keeps its role as a
full arbitrary XOR target. No factorization, scorer, or truth table was
modified.

| J | Max cache wires | T budget/pass for 15× | Cheapest compiler T/pass | Modeled ratio |
|---:|---:|---:|---:|---:|
| 1 | 110 | 3120 | 9600 | 7.4130× |
| 2 | 103 | 3004 | 6688 | 9.4188× |
| 3 | 96 | 2893 | 5600 | 10.3924× |
| 4 | 89 | 2786 | 5168 | 10.7360× |
| 5 | 82 | 2682 | 4280 | 11.8011× |
| 6 | 75 | 2582 | 5505 | 9.9702× |
| 7 | 68 | 2485 | 8023 | 7.6062× |
| 8 | 61 | 2391 | 8257 | 7.3286× |
| 9…16 | 54…5 | 2301…1740 | no width-feasible split | — |

The exact J=4 positive control builds all 19 circuits and was sent through
the unchanged official verifier and an independent dirty-word simulator.
The predicted count matches the verified T count. The J=5 analytical
compiler count independently matches the earlier verified quotient receipt.
The existing layered J=5 family outperforms both full-cache controls.

This is not a bound for all exact compilers, reordered valid trees, or
different factorization shapes. J=5 specifically preserves the periodic
five-column angle-bit relations under the streaming delta operation. The
best tested J=4 split required 456 independent mixed output directions over
19 lanes versus 385 over 15 lanes for the J=5 split, in addition to paying
four more full-cache initializations. A different synthesis architecture
would need to overcome that cost; changing J alone is not supported.

## Reproduce

From the repository root, set the variables and environment in the
[Round 01 README](../round01/README.md#reproduce-from-the-repository-root).
The control imports the unchanged Round 01 compiler.

```bash
ROUND01="$S21/research/round01"
ROUND05="$S21/research/round05"
R4=$(mktemp -d)
export PYTHONPATH="$ROUND01:$PYTHONPATH"
python "$ROUND05/rebatch_envelope.py" --candidate "$S21"   --baseline-receipt "$ROUND01/receipts/s21-official.json"   --reference-receipt "$ROUND01/receipts/s14-official.json"
python "$ROUND05/rebatch_control.py" --candidate "$S21" --out "$R4" --batch 4 --split 4
python "$PKG/dfthcsos/verify.py" "$R4"
python "$ROUND01/check_angle_xor.py" "$R4" --basis --seed 241
```

[Screen](receipts/rebatch-envelope-summary.json) ·
[Official J=4 receipt](receipts/rebatch4-official.json) ·
[Independent arbitrary-word regression](receipts/rebatch4-independent-xor.json)
