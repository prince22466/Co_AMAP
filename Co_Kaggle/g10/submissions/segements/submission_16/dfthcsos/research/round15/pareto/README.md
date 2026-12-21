# Round 15: dispatch competing FeMoCo orbital edits under one compiler budget

Start with the exact Round 14 compact C12 geodesic archive after inactive
high-branch completion for J8 (SHA-256
`81fa6694478aea5a48f86bd347bfcf2b657e790cc36b9ab8ff53b11269a865e1`).
It has E2=2.88291701010227 Ha, J8 1,171 CCX per pass and 128 ANGLE qubits.
The entire live comparison uses J8 and caps it at 1,237 CCX per pass,
the Round 14 **λ=52 projection**, not an official score prediction.

One common forward exact PSD sweep gives the proposal starting state.
At each group, build a single six-bit spectral/geodesic proposal with
13 residual modes and the same allowed angles for all geometry arms.
Generate its whole-group and split 64-address-window variants, each
with all selected rows or a deterministic alternating half. Preserve
the same one-body words and shared template bits. Give exactly the same
nonduplicate slate to all three dispatches, so the comparison isolates
how they *choose from* a slate rather than how rows are proposed.
The frozen arm only runs the common forward and final reverse refits.

Every accepted transaction beats exact same-words PSD refitting at its
group and fits the live emitted-lookup budget. Each outstanding offer
keeps the residual projected onto its own candidate feature span;
accepted group edits update those restrictions exactly by the difference
of two PSD Gram matrices. Score arithmetic is independently checked
against the actual packed residual after each accept. The dispatches:

* **Cyclic:** visit the groups in address order, choosing that group's
  largest feasible added chemical benefit above its same-words re-fit.
* **Global gain:** visit whichever remaining group has the largest
  feasible added benefit.
* **Global ratio:** maximize benefit divided by
  `1 + max(0, incremental live J8 CCX/pass)`. Negative marginal cost
  neither clamps budget spending nor gives infinite priority: it ties
  unit-price zero cost on ratio and wins the final cost tie-break.

Each group can be accepted at most once. The live exact lookup bill is
recomputed before choosing another group, so shared 64-row windows
are not assumed additive. The number of revaluations naturally differs
between cyclic and global dispatch and is logged. All arms finish with
one reverse block PSD refit and official word-only E2 evaluation. The
same input/seed/projection/cap are used; this does not assess arbitrary
six-bit charts or prove global optimality.

## Reproduce

Use the fixed original target and original angle tree via the Round 14
[geodesic workflow](../../round14/geometry/GEODESIC.md), including the
pinned organizer FCIDUMP. For `R14_J8`, repack the Round 14 geodesic diagnostic with its exact
J8-completed lookup's `submission.npz`:
```bash
python "$R/round15/pareto/rebuild_j8_checkpoint.py" \
  "$R14_PATHS/diagnostic.npz" "$R14_COMPLETED/exact/submission.npz" "$R14_J8"
```
The pinned input was reproduced byte-for-byte this way. Add Round 14 geometry to its
existing Python path.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$R/round14/geometry:$PYTHONPATH"
python "$R/round15/pareto/test_ranked_lookup.py"
python "$R/round15/pareto/ranked_lookup.py" "$S14" "$R14_J8" "$OUT" --check
```

The emitted J8 lookup width/Toffoli counts must match the predicted
static numbers and all dirty target/padding/undo applications must pass.
No official full score is implied by these compact runs.


## Coarse shared slate: the price did not fix the granularity

The four arms used one geometry slate of **88 offers / 127,305 screened
rows**. Each emitted J8 set passed **81,920** actual dirty, pad and undo
applications, including verification against static counts.

| Dispatch | Official word E2 (Ha) | J8 forward CCX | Accepted groups |
|---|---:|---:|---:|
| [Frozen PSD](coarse-weights.json) | 2.876650216 | 1171 | 0 |
| [Cyclic](coarse-cyclic.json) | **2.873400526** | 1228 | 1 |
| [Global gain](coarse-gain.json) | 2.873744667 | 1237 | 1 |
| [Global ratio](coarse-ratio.json) | 2.873744667 | 1237 | 1 |

The two global rankings made the same transaction, spending all 66
available CCX on a single group. Cyclic used 57 CCX. The global edit
has greater *immediate* exact PSD gain but loses its tiny advantage
after the fixed final PSD refit. This is a negative result for a
coarse globally ranked one-shot slate, not a result about all
Pareto-style selection.

Separately, [inactive branch completion](coarse-cyclic-completed.json)
on the coarse cyclic winner preserves its exact registered E2 while
reducing J8 1228→1213 CCX (Q128) and J7 1353→1270 CCX (Q122).
Only the selected J8 emitted lookup was rechecked after completion.

## Finer shared slate

A second common slate adds up to four selected single-row changes per
group and a joint edit for the two highest-ranked rows. Selection uses
the closed-form Frobenius gain while freezing the group's incumbent
weights. In packed notation a row-feature change `d` updates the
group factor by `w_i d^T`, so its Gram change is
`v d^T + d v^T + (w_i^T w_i) d d^T`, with `v = X^T w_i`.
The oracle verifies this screen against the dense calculation. Final
tests still use exact PSD refit and live costs, never the surrogate.

```bash
python "$R/round15/pareto/ranked_lookup.py" "$S14" "$R14_J8" "$OUT_ATOMIC" \
  --row-offers 4 --arms cyclic gain ratio --check
```

The geometry arms share **223 offers** with no extra geodesic screen rows,
and all three pass **81,920** dirty/padded-address/undo applications.
Comparison with the coarse stage changes exact trial counts and masks,
not the underlying orbital bank.

| Dispatch | Official word E2 (Ha) | Exact J8 CCX | Groups accepted | Post-completion J8 CCX |
|---|---:|---:|---:|---:|
| [Cyclic](fine-cyclic.json) | 2.867067573 | 1236 | 6 | [1215](fine-cyclic-completed.json) |
| [Global gain](fine-gain.json) | 2.863408297 | 1237 | 9 | [1214](fine-gain-completed.json) |
| [Global ratio](fine-ratio.json) | **2.863324549** | **1234** | **13** | [1218](fine-ratio-completed.json) |

Finer edits matter more than the pricing heuristic itself. At this
checkpoint the ratio is 0.1306% lower E2 than cyclic and 2 CCX cheaper,
but practically ties the raw global gain result on chemistry. The
group accept count rises 6→13 without increasing resource spend.
The ratio result is 0.463% lower E2 than pure final weight sweeps.

Final inactive branch completion preserves all three chemistry results
and all selected J8 sets pass another 81,920 dirty checks each.
It changes the cost-vs-quality ordering: raw global gain is now four
CCX cheaper than the ratio winner, for only 0.083748 mHa higher E2.
The recompleted ratio winner has λ=52 projection 111,085,884 and
19 CCX of forward J8 headroom. It is not dominant across both metrics.
For another iteration, the repacked J8 ratio archive SHA-256 is
`eac334b3294a0850b116ee402703b0dcf07840a2ecec15a7875637040e46eaf6`.

The 0.020 Ha E2 gate is still missed by over 143×, so none of these
molecular/lookup fits is an official submission score. Price-aware
row bundles are worth retaining as a local optimizer after a much
broader orbital initialization, not as the primary route to 30×.


For each post-completion receipt, run the same Round 13 composition tool
on the selected diagnostic archive, e.g.:

```bash
python "$R/round13/composition/complete_after_unlock.py" \
  "$OUT_ATOMIC/ratio/diagnostic.npz" "$OUT_RATIO_COMPLETED" --sweeps 5 --checks 16
python "$R/round15/pareto/rebuild_j8_checkpoint.py" \
  "$OUT_ATOMIC/ratio/diagnostic.npz" "$OUT_RATIO_COMPLETED/exact/submission.npz" "$R15_J8"
```
