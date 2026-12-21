# Cross two early constraints under one training protocol

Scope: unchanged fixed FeMoCo, R24/B25/C18 at six bits, two greedy and two
native sweeps, seed 839. Same starting proposal generator and grouped PSD fit
in all four arms. The sensitivity grid uses the 18 Round 8 sensitivity
columns at stride four. The window constraint uses up to 16 Round 8-style
compression locks per live 256-address window. Both window arms use
identical labels; pairs with two coarse endpoints are dropped from both.
When only one endpoint is coarse, parity repair adjusts the fine endpoint.
The coarse mask applies to two-body rows; regenerated one-body words are
included in measured lookup counts but do not certify E1 or an official score.

This is an interaction experiment, not a replication of the separate
Round 8 mixed-grid training loop: here all arms use Round 8's window fitter.
The solver's internal error is checked by the unchanged official E2 word
evaluator and lookup Toffolis count actual in-memory emitted circuits.
Use the same pristine S14 archive, FCIDUMP, and Round 6 matched R24 early
seed as Round 8's early-window experiment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R3="$P/research/round3"; R4="$P/research/round4"
R5="$P/research/round5"; R7="$P/research/round7"
R8="$P/research/round8"; R9="$P/research/round9"
export PYTHONPATH="$R8/init:$R7/joint:$R7/architecture:$R5/budget:$R4/budget:$R4/precision:$R3/budget:$R3/fit:$P/research:$P:$V"
F="$R9/factorial"
python "$F/test_factorial.py"
for arm in control grid window grid-window; do
  flags=()
  [[ "$arm" == *grid* ]] && flags+=(--grid)
  [[ "$arm" == *window* ]] && flags+=(--window)
  python "$F/factorial.py" "$S14" "$PILOT" "$OUT/$arm" --mask "$F/mask.json" \
      --greedy 2 --native 2 --lanes 16 "${flags[@]}"
done
```

| Constraint | Final official word E2 (Ha) | Emitted ANF DFS T/pass | Peak ANGLE Q |
|---|---:|---:|---:|
| Unconstrained control | 2.019403 | 3,058 | 122 |
| Sensitivity grid | 2.230474 | 2,968 | 122 |
| 38 partial windows | 2.079489 | 2,982 | 122 |
| Grid and the same 38 windows | 2.214896 | 2,887 | 122 |

The joint fit saves 171 T/pass (5.59%), but E2 increases 9.68% vs control.
The joint arm has somewhat lower E2 than grid alone and 81 fewer T/pass;
under this seed the interaction is favorable relative to independent
penalties (E2 interaction contrast −75.664 mHa), not relative to the
unconstrained fit. All four fail the unchanged 0.020 Ha E2 gate and are
far outside the projected lookup budget. The 48-lock window-only Round 8
run remains a different arm; there are 38 common locks after filtering here.

The combined table passed the [exact lookup test](exact-check.log):
eleven circuits × 4,096 inputs × forward/undo. To reproduce it, run
`python "$F/check_factorial.py" "$OUT/grid-window/diagnostic.npz" "$OUT/grid-window-exact"`
with the same dependencies.
