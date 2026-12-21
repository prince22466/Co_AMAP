# Round 9: fixed FeMoCo molecular support screen and receipt audit

## Independent audit of the existing best

The [Round 6 official receipt](../../round6/receipts/tenth-official.json) at
PR head `07854a24e6ceacc3b51abdab0babbd121614e5c4` has Git blob
`3d8af40d99f8b395b7fca2483444c53dc845bb3a`, matching the audited local receipt.
The audit checked the exact official FCIDUMP digest and byte count, all 16
candidate file digests/sizes, the canonical submission hash, the existing shot
accounting, unchanged official word-domain chemistry and angles/preparation
resource arithmetic. It did **not** rerun the previous 254,464 trajectory
simulation. Static forward Toffoli-like instructions matched the recorded
simulated count exactly.

Existing verified score remains **1,831,370,952.7719707**, **1.83228831015×**
versus stock S14. The R6 family has 126 actual ANGLE qubits (681 scored qubits),
54,436 scored Toffolis, E1 12.560320 mHa, E2 19.861075 mHa, raw Lambda 298.518853
and gap 4.116127 Ha. The 30× threshold remains 111,853,319.61051792; the R6 cost
is 16.373× above that threshold. See [audit](receipt-audit.json).

## Should early precision selection consider the molecular residual?

The R8 sensitivity rule ranks ANGLE columns by each row's angular perturbation
and weight norm. It does not see cancellation between rows or which residual
Hamiltonian direction actually needs that movement. With packed symmetric atom
features `a(u)=svec(uuᵀ)`, let `X=Wᵀa(u)` (stack across groups) and
`R=T−XᵀX`. For an actual column snap, decode the modified words and compute the
finite channel displacement `D_j`. Rank the snap by an approximate change of
squared E2:

- signed term `c_j=−4⟨D_j,XR⟩`;
- positive curvature estimate from the Rademacher sketch of
  `D_jᵀX+XᵀD_j` with 32 columns.

The independent rule uses `c_j+M_jj`. The coupled greedy rule uses the
additional cross terms in the sketch Gram matrix `M`. Neither is a bound:
they omit the quadratic-in-displacement residual interaction and cross-column
nonlinear decoder changes. Checked numerically on a synthetic centered
directional derivative and positive-semidefinite sketch fixture. Real
perturbations are then evaluated by exactly recomputing the original packed
molecular residual, using fixed physical weights and the unchanged shift.

A is the R8 mixed-grid unconstrained control. B is the separate R8 early-window
unconstrained control (same molecule, shape 24/25/18 and b6; different fit
procedure; **not** an independent molecule). Each mask snaps exactly 18 of 75
columns to stride four. All five arms change the same number of columns;
no orbital/weight refit, one-body test, circuit compilation or score is claimed.
Entries below are **added E2** in mHa (lower is better). Base E2 is
2.643388 Ha for A and 2.019403 Ha for B.

| Calibrate → test | R8 sensitivity | Gram curvature only | Signed coupled | Signed independent | Random |
|---|---:|---:|---:|---:|---:|
| A → A | 7.108 | 7.499 | 6.633 | **6.259** | 997.488 |
| A → B | 9.283 | 9.005 | 8.746 | **8.182** | 1045.021 |
| B → A | 7.141 | **6.354** | 6.800 | 6.800 | 997.488 |
| B → B | 8.817 | 7.991 | **7.778** | **7.778** | 1045.021 |

Signed independent lowered clipping penalty vs the R8 row proxy in all four
directions, by 0.34–1.10 mHa, but the improvement is only 0.013–0.055% of the
starting state. Random clipping is several orders of magnitude more damaging.
Most columns were shared between row and Gram masks; the cross-column coupling
did not beat the simpler signed independent ranking. This is a cheap tie
breaker within an already useful support prior, not evidence that it changes
early-fit convergence, compiled cost, or chemistry acceptance. An appropriate
control if the mixed-grid trajectory survives is an identical from-scratch fit
changing **only** the 18-column mask, with emitted resource and exact word checks.

## Reproduction

Set `P` to Submission 16's dfthcsos directory, `V` to the hydrated organizer
verifier package parent, `FCI` to the exact organizer FCIDUMP, `A` to
the Round 8 `algebra` matched control's `diagnostic_seed.npz` and `B` to the
Round 8 `init` baseline's `diagnostic.npz`. See [algebra reproduction](../../round8/algebra/EARLY_MIXED_GRID.md)
and [window reproduction](../../round8/init/EARLY_WINDOWS.md). The audit uses
`FAMILY` from the Round 6 tenth-plane rebuild. `G10` is the enclosing
`Co_Kaggle/g10` directory. Generated model files aren't tracked.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R3="$P/research/round3"; R6="$P/research/round6"; THIS="$P/research/round9/gates"
export PYTHONPATH="$V:$R3/budget"
python "$THIS/audit_receipt.py" "$FAMILY" "$R6/receipts/tenth-official.json" \
  "$R6/receipts/tenth-manifest.json" "$P/results/s14_official.json" "$FCI" \
  --out "$OUT/receipt-audit.json"
python "$THIS/snap_geometry.py" --self-test --g10 "$G10" --fcidump "$FCI" \
  --cases "$A" "$B" --out "$OUT/snap-geometry.json"
```

[Full screen receipt](snap-geometry.json) records archive digests and masks.
