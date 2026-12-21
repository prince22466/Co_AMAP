# Round 11: improve marginal selection and target uncovered FeMoCo directions

Fixed FeMoCo76o113e compact R27/B23/C16, five-bit words. Every
arm starts from Round 10's four-sweep diverse continuation at 4.012135 Ha.
The fixed target, shifts, chart and every low-three-bit entry are unchanged.
All arms try exactly one proposed replacement and one unchanged-orbital
PSD fit per group; unweighted exact chemistry gain decides acceptance.
No score or verifier acceptance is asserted.

## Two changes to the proposal heuristic

For a candidate at a currently unassigned address, let $v$ be its
packed rank-one feature, projected off the already selected rows and
renormalized to unit norm. Let $Q$ be an orthonormal basis for the
selected rows and $K=Y Y^T$ the positive spectral sketch used by the
Round 10 sampler. The stock rank score equals $v^T K v$. We also try
ranking by the increase in captured **squared Frobenius** strength:
$$
\left\|[Q,v]^TK[Q,v]\right\|_F^2-\left\|Q^TKQ\right\|_F^2
=(v^T K v)^2+2\|Q^T K v\|^2.
$$
It includes couplings to captured directions, aligns with the squared
chemistry error, and can be evaluated without building $K$.
The synthetic projector test checks the entire ordered selection against
explicit packed PSD algebra.

The second change discounts the immediately preceding best incumbent
PSD refit $Z$ in the geometry-scoring residual:
$R_{\rm proposal}=R_{\rm group}-\alpha Z^T Z$. This removes some of the
already representable group contribution so proposed orbitals focus on
missing directions. The original signed residual, one-orbital-per-slot
constraint, and rank cap are unchanged in the actual acceptance objective.
The `--mix 1` arm removes all of the preceding refit's contribution.
This is not a refit on a changed target.

## Run

Use the Round 10 geometry environment and its R10 checkpoint from the
[R10 documented continuation](../../round10/geometry/ADDRESS_CONDITIONED_RESEED.md).
Add the Round 10 geometry directory and Round 9 template directory to
PYTHONPATH, and set START to that further/diverse diagnostic archive.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R="$P/research"
T="$R/round11/orbital"
export PYTHONPATH="$R/round10/geometry:$R/round9/template:$PYTHONPATH"
python "$T/innovation.py" --test
for arm in stock cross mix cross-mix global; do
  flags=()
  [[ "$arm" == *mix* ]] && flags+=(--mix 0.6)
  [[ "$arm" == global ]] && flags+=(--mix 1.0)
  [[ "$arm" == cross* ]] && flags+=(--cross)
  python "$T/innovation.py" --source "$S14" --archive "$START" \
      --out "$OUT/$arm" --sweeps 3 "${flags[@]}"
done
```

To compare choices of sketch width under an equal candidate count,
stock 6 modes ×10 atoms plus ten density vectors is compared with
4×14+14, 9×7+7 and 13×5+5, each giving **70** non-axis, non-incumbent
physical vectors. The number of projected rows and number of actual
acceptance evaluations remain fixed; diagonalization cost may vary.
Use the same command with `--cross --modes M --atoms A` and the same
seed, target, original archive and three sweeps.

## Result on the same initial physical dictionary

| Arm | Exact E2 (Ha), after 3 sweeps | Emitted T/pass, peak ANGLE Q | Relaxed frozen-span floor (Ha) |
|---|---:|---:|---:|
| Stock diverse, trace rank | 3.897045 | 1,245 / 115 | 1.523712 |
| Frobenius marginal, no deflation | **3.394633** | 1,245 / 115 | 1.584462 |
| Trace rank, 60% deflation | 3.974492 | 1,245 / 115 | 1.543299 |
| Frobenius marginal + 60% deflation | 3.877886 | 1,245 / 115 | 1.612458 |
| Trace rank, full deflation | 3.995479 | 1,245 / 115 | 1.561139 |

Identical 316,710 projected rows were screened in each condition; the
best marginal arm accepted 62 of 81 group reseeds vs 37 stock. It cuts
E2 **12.89% versus the matched stock** (15.39% vs the R10 input) without
increasing emitted gates or qubits. Its exact word table passed
[90,112 simulated dirty target/padding checks](exact-cross.log); recheck via
`python "$R/round9/template/emit_templates.py" "$OUT/cross/diverse/diagnostic.npz" "$OUT/exact-cross"`.
The same assumed λ=52 illustrative J7 cost is 107.889M, **not** a
submission score. E2=3.394633 is about **170×** the 0.020 Ha E2 gate.
Unlike the actual group-restricted loss, the relaxed fixed-span floor
of the cross arm is slightly worse than the R10 input's 1.561139 Ha and
worse than stock on this trajectory. This suggests better alignment with
usable group/rank structure, not better global pair-span expressivity.
The two incumbent-deflated initializers did not pay off here; full
deflation accepted no orbital changes across all three sweeps.

### Spectral width with exactly equal proposal counts

| Frobenius scoring, positive modes × vectors per mode | Exact E2 (Ha) | Emitted T/pass, peak ANGLE Q | Relaxed frozen-span floor (Ha) |
|---|---:|---:|---:|
| 4 × 14 | 3.379054 | 1,245 / 115 | 1.600573 |
| 6 × 10 | 3.394633 | 1,245 / 115 | 1.584462 |
| 9 × 7 | 3.432997 | 1,245 / 115 | 1.565394 |
| 13 × 5 | **3.330674** | 1,245 / 115 | **1.515035** |

All four match in projected row count; the widest best is 1.88% lower
in E2 than the six-mode marginal arm and 14.53% lower than the original
matched six-mode trace rank. Unlike the six-mode marginal arm, it
improves the relaxed span floor relative to the R10 input. The best
13-mode result also has its own [exact replay](exact-cross13.log):
11 circuits × 4,096 inputs × 2 applications. To reproduce it, add
`--cross --modes 13 --atoms 5`, then run the same emit template on that
output. Its E2 still exceeds 0.020 Ha by 167×.

### Starting-vector stability

Repeated stock and six-mode marginal with `--seed 75031` instead of
41036. Final word-only E2 and emitted resources reproduce to reporting
precision (see seed2 receipts), and the [packed fitted Gram
differences](receipts/seed-check.json) are under $1.9\times10^{-14}$
even though the actual word tables differ. This checks eigensolver
starting-vector stability for one **molecular checkpoint**, not
generalization to independent models or datasets. Reproduce by running
both arms again with the changed seed under output directories
`seed2-stock` and `seed2-cross`, then using
`python "$T/seed_check.py" "$OUT"`.

A 13-mode stock trace rerun (same command as the winning width,
without `--cross`) gives **3.910838 Ha** at the same proposal count,
1,245 T/pass and Q115. Thus at identical depth, width and candidate
count the 13-mode Frobenius marginal gives **14.83% less exact E2**.
Its unrestricted 1.515035 Ha frozen-span floor is not better than
the 13-mode stock floor of 1.490486 Ha, reinforcing the distinction
between usable grouped accuracy and ungrouped span coverage.
