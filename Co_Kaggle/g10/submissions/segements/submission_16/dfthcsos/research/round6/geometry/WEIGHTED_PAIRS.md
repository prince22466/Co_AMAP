# Round 6: diagonal-linked weighting in a joint FeMoCo fit

The preceding native six-bit R24/B25/C18 comparison found that
diagonal–diagonal and diagonal–off-diagonal pair blocks contribute much
of the squared residual after rounding. Does targeting those blocks
during joint training improve the actual rounded fit?

Using the identical native six-bit R24/B25/C18 start from the preceding
round, multiply diagonal physical pair coordinates by `sqrt(a)`
on both axes of the Gram residual. Thus each diagonal–diagonal entry
gets weight a², each diagonal–off-diagonal entry weight a, and the rest
weight 1 in the squared norm. Fit both orbital directions and channel
coefficients using the established fixed-shift packed-pair parameterization.
All arms run 90 joint L-BFGS iterations using `a∈{1,1.5,3}`, then
90 joint iterations with `a=1` from the saved continuous state.
Each stage uses its matching target's top 440 eigendirections during
optimization and measures the unrestricted physical residual separately.
The control also restarts L-BFGS at the same boundary. Each terminal
continuous state is rounded and polished with the identical four-sweep
unweighted six-bit word procedure, then cross-checked on the unchanged
official two-body kernel.

A small fixture compares the new analytic gradient against directional
finite differences and the full `S (XᵀX−H) S` norm. No change to the
reference Hamiltonian, shifts, chart, official evaluator, or circuit.

| First-stage diagonal weight | Stage 1 exact E2 (Ha), continuous | Stage 1 DD squared error (Ha²) | Stage 2 exact E2 (Ha), continuous |
|---:|---:|---:|---:|
| 1.0, matched control | 0.442625 | 0.029219 | 0.409500 |
| 1.5 | 0.456947 | 0.018130 | 0.418916 |
| 3.0 | 0.495765 | 0.008407 | 0.431810 |

Stronger diagonal emphasis did reduce DD error by 71.2% at the first
boundary, but increased the other two blocks and worsened unweighted
chemistry. Unweighted recovery did not close the continuous gap. This
tests a specific soft weighting schedule, not all structured training
or any general limit for the shape.

## Reproduction

Set `S14` to the original Submission 14 archive, `FIT` to the round-3
fitting helpers, `R2` to the directory containing the round-2
`packed_fit.py`, and `V` to the official package parent with the
checked FCIDUMP. `START` is the round-5 R24/b6 relocated-then-trained
archive at the `cross-only-requantized/diagnostic_seed.npz` output
of its documented procedure. Rebuild that archive first if needed.

```bash
bash run.sh "$S14" "$FIT" "$R2" "$V" "$OUT" "$START" 6
```

All generated NPZ archives are diagnostics. They are not sourced from
another entrant and need not be checked into the PR.

### Actual six-bit words

| First-stage diagonal weight | Native E2 after four exact-word polish sweeps (Ha) |
|---:|---:|
| 1.0, matched control | 0.8037581244 |
| 1.5 | **0.8014965439** |
| 3.0 | 0.8089346232 |

Moderate weighting is 0.281% better than the matched control on the native
lattice despite being worse before rounding. Strong weighting is 0.644%
worse after rounding. Even the best native result is 40.1× the 0.020 Ha E2
limit. There is no scored improvement, and the gain is too small to
establish priority over changing the groups/word geometry. The identical
starting archive and all optimizer/word checks are pinned by digest in
the compact receipt.

A fixed-dictionary witness on the three final native archives gives
grouped lower bounds 0.791183, 0.788275, and 0.798098 Ha (control,
moderate, strong). Even permitting signed, unlimited-rank refits within
the fixed moderate groups could therefore remove at most 1.65% of its
error. If group boundaries are removed entirely, the moderate floor is
0.542468 Ha, slightly worse than the control's 0.541455 Ha. This
suggests that the small gain concerns grouping of available directions,
not increased global orbital span; none of these fixed dictionaries can
approach the gate. These are bounds conditional on the measured frozen
dictionaries, not global bounds on R24/B25/C18. See
`ablated-fixed-dictionaries.jsonl`; reproduce with the round-3
`budget/frozen_dictionary.py` on each exact generated archive at six
bits.
