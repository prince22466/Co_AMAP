# Round 8: address-window-constrained FeMoCo dictionary pursuit

Original FeMoCo76o113e, unchanged official word evaluator and fixed shifts.
This is a compact numerical diagnostic, not a submission. It compares
R24/B25/C18 at 6 bits from the same empty reconstruction and linked
diagonal/cross residual proposals (seed 839) for two greedy passes and two
native joint coordinate passes. The matched control uses the same physical
sign gauge but no lookup constraints. No submitted circuit score is claimed.

Unlike Round 7, a lookup constraint is active **before the first block is
accepted**. The first arm has no extra restrictions. The second partitions
the 1,024-address padded table into four disjoint truth-prefix windows of
256, three of which have live addresses. Within each live window, select
up to 16 or 32 disjoint Givens-column pairs at stride 7. Make their XOR LSB depend only
on the local high part of that window (constant on 64-address bins), with
zero target on the final partially populated bin. Labels are calibrated
once on the early R6 starting checkpoint: choose the lower total
Givens-amplitude cost of changing parity to zero or one in each bin.
No R6 orbital vector is inserted into the new dictionary.

For every candidate, round to b6, use the exact physical sign gauge, and
repair invalid bits with one legal tick in the cheaper of the two orbital
directions. The per-angle pre-rotation amplitude is a move-ranking
heuristic only. Full packed Frobenius residual gain, including rank-capped
PSD coefficient fitting, selects each accepted dictionary. Native sweeps
use the same projection, the same step size list and unchanged incumbent
as a control. The one-body words are regenerated from each output
Hamiltonian and then obey the same window constraints; for these diagnostic
zero offsets only the exact two-body E2 is used as chemistry evidence.
The entire resulting table is used for exact Shannon-window and ANF DFS
circuit counts.

## Reproduction

Set `P` to Submission 16's dfthcsos directory, `V` to the hydrated official
verifier package parent, `S14` to the stock Submission 14 archive, and
`EARLY` to the Round 6 matched R24 b6 first-pursuit archive
`r24-b25-c18/start/diagnostic_seed.npz`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R3="$P/research/round3"; R4="$P/research/round4"; R5="$P/research/round5"
R7="$P/research/round7"; R8="$P/research/round8"
export PYTHONPATH="$R7/joint:$R7/architecture:$R5/budget:$R4/budget:$R4/precision:$R3/budget:$R3/fit:$P/research:$P:$V"
python "$R8/init/early_windows.py" "$S14" "$EARLY" "$OUT/control" --lanes 0
python "$R8/init/early_windows.py" "$S14" "$EARLY" "$OUT/window16" --lanes 16
python "$R8/init/early_windows.py" "$S14" "$EARLY" "$OUT/window32" --lanes 32
```

All input/output digests, exact emissions and checkpoint E2 values are
recorded in JSON; generated NPZ and circuit binaries are not tracked.

## Result

| Arm | Exact E2 after first greedy pass (Ha) | Exact E2 after all 4 passes (Ha) | Shannon forward T / Q | ANF DFS forward T / Q |
|---|---:|---:|---:|---:|
| Unconstrained control | 4.320566 | 2.019403 | 3,069 / 115 | 3,058 / 122 |
| 16 local bit planes per window (48 total) | 4.321777 | 2.032563 | 2,973 / 115 | 2,962 / 122 |
| Up to 32 local bit planes per window (95 total) | 4.230061 | 2.230648 | 2,879 / 115 | 2,868 / 122 |

The 48 partial constraints increased terminal E2 by **0.652%** and saved exactly
**96 forward Toffolis**, about 3.13% at the same Shannon geometry without
adding width. This is on a much earlier, different fit trajectory from the
late full-plane ablation; it does not isolate timing independently from the
change in constraint type. The 95-plane sensitivity increased terminal E2 **10.46%** and saved **190 T**
(6.19% at fixed Shannon geometry). It won on the first pursuit sweep but
lost to the control after the same remaining budget. All tables miss both
chemistry and resource budgets by large margins.

Each of the eleven emitted lookup batches for the 48-plane arm passed
4,096 exhaustive basis inputs (all 1,024 addresses, including padding, with
four randomized incoming words), both forward and undo: 90,112 simulated
trajectory applications. Address, workspace and phase checks all passed.
This tests exact lookup semantics, not full submission acceptance.
