# Round 12: compose quarter-turn polish with improved marginal reseeding

The starting checkpoint is the Round 11 13-mode Frobenius-marginal
`cross-13m/diverse/diagnostic.npz` (R27/B23/C16, five-bit words),
whose unmodified FeMoCo word-only E2 is about 3.330674 Ha. The target,
fixed shifts, tree, address ordering and every low-three-bit entry
stay unchanged. The accepted b5 branch switch is a physical quarter
turn on one Givens coordinate, preserving the three least significant
bits. All final tables are checked by the unchanged word evaluator
and emitted under the same exact J7/L6 budget, 1,245 forward
Toffolis per ANGLE pass. This does not claim an official score.

## Matched designs

**Composition check.** Reuse the unchanged Round 11 finite beam
search (96 initial candidates, 24 shortlisted, beam width 3, up to 3
disjoint-row changes per group), but start from the stronger R11
orbital checkpoint instead of the old R10 input. Compare against
weights-only with the same three alternating forward/reverse/forward
group sweeps and the same exact PSD block-refit quantization contract.

**Order check.** A separate driver combines the unmodified finite
move (F) with the R11 13-mode ×5-atom marginal proposal (M) in the
orders MFF and FMF. These arms receive one marginal sweep and two
finite sweeps each, the same forward/reverse/forward group ordering,
and the same cap. The exact trial count can vary slightly with the
compound beam's row collisions. Proposal eigensolver starting-vector
seed is deterministic as a function of sweep position and group index,
so the comparison measures these full schedules, not an isolated
causal effect of update order under identical realized proposals.
The diagnostic compares the exact word E2 after cyclic updates;
it is not a wall-time comparison. Marginal and finite methods have
different candidate evaluation budgets per group.

Every retained phase accepts an exact reduction in the fixed molecular
objective and rolls back an over-budget sweep. One-body diagnostic
words are rebuilt from the group model and re-projected into the same
low-three-bit structure. No claim is made for one-body compliance or
full shot verification on these large chemistry rejects.

## Reproduction

Use the untouched S14 and official FCIDUMP. Set `P` to S16 dfthcsos
and `V` to the hydrated verifier package's parent. Reproduce the
starting checkpoint with
[Round 11 orbital marginal](../../round11/orbital/README.md)
(`--cross --modes 13 --atoms 5`). Then run:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R="$P/research"; HERE="$R/round12/compose"
export PYTHONPATH="$R/round11/orbital:$R/round11/polish:$R/round10/geometry:$R/round10/labels:$R/round9/template:$R/round8/init:$R/round8/budget:$R/round7/joint:$R/round7/architecture:$R/round5/budget:$R/round4/budget:$R/round4/precision:$R/round3/budget:$R/round3/fit:$R:$P:$V"
for arm in weights finite; do
  python "$R/round11/polish/local_branches.py" --s14 "$S14" --seed "$START" \
      --out "$OUT/$arm" --mode "$arm" --sweeps 3 --cap 1245
done
for arm in MFF FMF; do
  python "$HERE/ordered_composition.py" --s14 "$S14" --seed "$START" \
      --out "$OUT/$arm" --schedule "$arm" --cap 1245
done
```

All input and output SHA-256 values are pinned by the JSON receipts.
NPZ and circuit binaries are generated, not tracked.

## Result

| Same R11 checkpoint | E2 after sweep 1 (Ha) | Sweep 2 | Sweep 3 | Forward T/pass | Peak ANGLE Q |
|---|---:|---:|---:|---:|---:|
| Unchanged-orbital PSD refits | 3.298740 | 3.292704 | 3.289637 | 1,245 | 115 |
| Finite quarter-turn polish | **3.199598** | **3.145541** | **3.114344** | **1,245** | **115** |

Thus the local move gives **5.33% lower exact E2** than the same
weights-only continuation, and **6.50% lower** than the stronger R11
starting checkpoint. The three sweeps tested 11,044 projected
branch subsets and accepted 181 phase switches (counting switches
rather than distinct coordinates). The relaxed frozen-span floor
improved from 1.515035 to 1.459869 Ha, evidence of changed directions
as well as a better grouped refit. This remains about 156× above the
0.020 Ha E2 gate.

The actual best finite table passed
[11 circuits × 4,096 addresses/dirty words × 2 applications](exact-finite.log),
90,112 simulated dirty-target, padding, and undo checks.
To reproduce it, run:
`python "$R/round9/template/emit_templates.py" "$OUT/finite/diagnostic.npz" "$OUT/exact-finite"`.
See the [weights](weights-receipt.json) and [finite](finite-receipt.json) receipts.

### Replacing one finite sweep with a marginal sweep

| Sequence | E2 after sweep 1 (Ha) | Sweep 2 | Sweep 3 | Forward T/pass | Peak ANGLE Q |
|---|---:|---:|---:|---:|---:|
| FFF (above) | 3.199598 | 3.145541 | 3.114344 | 1,245 | 115 |
| MFF | 3.260037 | 3.160141 | 3.113364 | 1,245 | 115 |
| FMF | 3.199598 | 3.156437 | 3.114103 | 1,245 | 115 |

Both mixed arms screened 105,570 rows in their one marginal sweep,
accepted respectively 19 and 17 group reseeds, and used 7,380 and
7,412 projected branch trials across their two finite sweeps.
The 0.000980 Ha (0.031%) difference between the numerically best mixed
order and FFF is too small on one trajectory to conclude meaningful
synergy. Use the tighter existing control for future comparisons.
The [MFF winner](MFF-receipt.json) passed its own
[90,112 simulated dirty-target, padding, and undo checks](exact-MFF.log);
the [FMF receipt](FMF-receipt.json) has exact emitted counts without a
separate exhaustive replay. The MFF replay uses the same command as
FFF with the input `"$OUT/MFF/diagnostic.npz"`.
