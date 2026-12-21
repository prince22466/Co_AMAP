# R23: four-slot residual / witness cohort search

Fixed FeMoCo data only. This experiment starts from the [R22 overbook continuation](../../round22/repriced/README.md), E2 1.527195517 Ha. SHA-256 `51495873914f909e96d6e592d698b4052d1035589417c2247e225dd033f92a09`; R20/B31/C15 with b6 and J8. No change to one-body words, chemistry source, or verifier. This is a staged word-kernel and exact lookup diagnostic, not a full pass or score.

At each group visit protect 27 rows by projected-channel pivots, then use a beam to select four orthogonalized Ritz-derived physical rows jointly (not a sum of independent per-row metrics). Compare:

* **Frozen:** same visits, fixed words, true rank-15 PSD local fit.
* **Residual beam:** Ritz lifts from the missing cross-block of the current rank-15 residual, then evaluate the whole candidate span by its compressed PSD objective.
* **Witness beam:** replace half of the same pre-dedup proposal allocation with Ritz lifts of the shifted, cached 12-sweep witness, then score each complete candidate span by the same PSD objective plus 0.4 times the increment of squared largest positive witness compression. A true PSD gain is still required. This combined intervention does not separately identify the effect of witness-based proposals and witness-based ordering.

For the third comparison only, group witnesses are a proposal heuristic; this is not a new chemistry verification. Group candidates can escape an old cut but continue to miss the gate. Preserve exact original inactive Givens words when possible, choose between two sign gauges by Hamming distance, and match the four words to slots with a minimum-cost assignment. Each accepted full group trial must satisfy a stock cost ceiling of 1,355 T/pass. That ceiling is a search screen, not proof it will rebase below the 1,251 T/pass planning cap. Certify the selected candidate using actual emitted lookups; all dirty checks include the exact flag words, padding and undo.

The stricter introductory screen requires all four chosen rows to be new; the residual arm cannot accept any affordable positive candidate and matches frozen. The witness arm selects one four-row cohort, achieving 1.522440450 Ha and a large local witness escape (0→0.150199 Ha), yet only modest E2 change. Exact order-3 rebase measures 1,237 T/pass at Q128, from 1,355 stock.

Allowing the optimizer to retain some incumbents in those same four slots improves the visit-matched result:

| Retained-slot arm | E2 after 20 visits (Ha) | Fitted rank | Exact symbolic-support floor (Ha) | Stock J8 T/pass |
|---|---:|---:|---:|---:|
| Frozen | 1.524022451 | 259 | 1.189053 | 1298 |
| Residual beam | 1.516958446 | 261 | 1.129433 | 1348 |
| Witness beam | **1.508195181** | **263** | **1.095639** | 1354 |

The witness arm changes groups 0, 1, and 5, while the residual arm changes 0, 1, and 2. Compare measured final T rather than raw T paths: single-order-3 rebase on residual is 1,239 T/pass; iterated L6 order-3 rebase on witness is 1,234 T/pass; both Q128 and 81,920 dirty checks pass. The latter is not a matched comparison of compiler variants. Remaining 0.020 Ha E2 gate is far below all symbolic floors. These bounds only reject fixed geometries. Observed budget blocks should not be mistaken for resource lower bounds.

## Reproduce

Use the unchanged fixed FeMoCo data and existing Round 16 runtime. Add the R22 witness reuse, R22 diverse, R20 coupling, R21 controls, R16 general and R19 witness directories to the ordinary scoring imports. For exact compilation also add R22 dispatch. Use one BLAS thread.

    python -m unittest -v test_witness_cohort
    python witness_cohort.py S14.npz continued-overbook.npz all-novel --beam 3 --width 4
    python witness_cohort.py S14.npz continued-overbook.npz retained --beam 4 --width 5 --retain
    python bounded_mixed.py all-novel/witness.npz all-novel-basis --order 3 --check
    python bounded_mixed.py retained/gain.npz gain-basis --order 3 --check
    python iterated_basis.py retained/witness.npz witness-basis --order 3 --check
    python decoded_support.py S14.npz support.json retained/frozen.npz retained/gain.npz retained/witness.npz

The exact lookup receipts include the input and per-batch counts. No fit outside this specific fixed molecular dataset was attempted.

## Matched five-sweep continuation

Five additional forward, PSD coefficient-only sweeps on each retained-slot result reached:

| Retained-slot arm | E2 after identical follow-through (Ha) | Fitted rank |
|---|---:|---:|
| Frozen | 1.513304169 | 259 |
| Residual beam | 1.505480132 | 261 |
| **Witness beam** | **1.494479928** | **263** |

The best is 1.24% below the equally continued frozen control, 0.73% below the residual beam, and 2.14% lower than the R22 starting checkpoint. The final candidate SHA-256 is `15358f8664caf71c13f1851b7b8aa008573ec9a80ba66a1ea742399f0fc35f8f`. Confirmed all angle words and tree metadata are bit-for-bit unchanged from each arm's first-sweep geometry. The already verified lookup therefore still applies; only coefficients changed. The 1.095639 Ha support floor still excludes this geometry. The measured result supports a modest bounded search gain, not a path proven to reach 0.020 Ha.

    for arm in frozen gain witness; do
      python exact_refit.py S14.npz "retained/$arm.npz" "continued-$arm" --sweeps 5
    done
    python iterated_basis.py continued-witness/diagnostic.npz final-basis --order 3 --check
