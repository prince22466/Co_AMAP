# Round 19: recover residual couplings by moving orbital rows between groups

The [Round 18 R20/B31/C15 fifteen-sweep exact archive](../../round18/tails/README.md)
uses 620 two-body rows but fits each group independently. Two important packed
coordinates may exist globally while no useful group contains both. This lane
tests reallocating row slots, not adding groups, channels, orbital support,
or normalization freedom.

Build orthonormal packed-feature bases Q_i and Q_j from the exact six-bit
words, remove their exactly shared principal directions, and measure residual
cross-block interaction ||Q_i^T E Q_j||_F² on the remaining bases. Greedily
choose disjoint pairs once. In each pair, score up to six donor rows by off-block
coupling into the receiving basis and shortlist up to six low-coupling outgoing
rows. All candidate fits use the exact same compact union basis to solve four
alternating PSD block updates (two per group) against the residual with both
old Gram blocks removed. Each accepted transaction must lower the exact
projected error relative to its local frozen refit and remain within at least
one exact J7/J8 lookup cap. The toy oracle checks a missing within-group cross
term where a copy opens access.

* **Frozen:** same pairs, visit order, and alternating block updates without
  geometric changes.
* **Swap:** exchange the donor and outgoing row between groups.
* **Copy:** put the donor row in the recipient group but keep it in the source.
* **Hybrid:** consider both for each shortlist, twice as many exact proposals;
  its result is not a matched-budget causal comparison to the other two arms.

All use two paired sweeps, the second in reverse order, with words for the
first 76 (one-body) rows byte-identical. Copy and swap have the same shortlist
size and exactly 1,440 proposals each; each proposal uses rebuilt coefficient
blocks, including the donor's block even for a copy.

| Arm | Accepted changes | Exact official word-kernel E2 (Ha) | Native J8 T/pass |
|---|---:|---:|---:|
| [Frozen](weights-receipt.json) | 0 | 2.233141958 | 1061 |
| [Exchange](exchange-receipt.json) | 18 swaps | 2.156854621 | 1094 |
| [Hybrid](mix-receipt.json) | 9 swaps, 11 copies | 2.101434903 | 1088 |
| [Copy](copy-receipt.json) | 20 copies | **2.097698499** | **1082** |

All emitted J8 variants used 128 ANGLE qubits and passed all 81,920 dirty XOR
and undo applications; assembled rank is 300 in all four at the recorded
relative thresholds. No shortlisted improving transaction hit the resource
guard. The equal-budget copy arm is 6.07% better than the paired frozen arm
with +21 native forward Toffolis per pass. The hybrid loses slightly despite
the wider local search because decisions change which geometry future sweeps
see. This is measured coupling improvement, not a way around the [R17 exact
sparsity obstruction](../../round17/structural/README.md). Every row is still
one of the original sparse geometry's orbitals. None meets 0.020 Ha E2.

## Composition with dormant lookup completion

Run the unchanged [native completion](../../round16/general/README.md) at the
same J8 shape on every arm. This step edits inactive words only and verifies
unchanged word-kernel E2. The frozen control's 1061 T improves to 1057 T;
exchange 1094→1064 T; hybrid 1088→1059 T; **copy 1082→1059 T**. Both the
hybrid and copy were separately completed at J7: 1339→1124 and 1335→1120 T,
respectively. The copy gets a λeff=52 scenario cost of 104.211M, with 192 T/pass
of J8 scenario headroom and +2 T/pass against the equally completed frozen
control. See the [frozen](weights-completion.json), [exchange](exchange-completion.json),
[hybrid](mix-completion.json), and [copy](copy-completion.json) receipts for exact
counts and invariance. This is not a full verifier score.

## Reproduce

Use the [Round 16 compiler setup](../../round16/general/README.md). Supply
the exact 15-sweep fitted checkpoint from [Round 18](../../round18/tails/README.md)
as `R20_15` (its digest is in each receipt), and run from this directory:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
python offblock_mix.py --test
for arm in weights exchange mix copy; do
  python offblock_mix.py --source "$S14" --archive "$R20_15" \
      --out "$OUT/$arm" --arm "$arm" --sweeps 2 --offers 6 --check
  python "$R/round16/general/native_completion.py" "$OUT/$arm/diagnostic.npz" \
      "$OUT/$arm-completed" --check --js 8
done
# J7 numerical completion is independent of the J8-retargeted word table.
for arm in mix copy; do
  python "$R/round16/general/native_completion.py" "$OUT/$arm/diagnostic.npz" \
      "$OUT/$arm-j7" --check --js 7
done
```
