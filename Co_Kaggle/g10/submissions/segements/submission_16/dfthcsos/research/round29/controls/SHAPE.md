# R29 shape reallocation: cost scenarios and a failed regrouping

A 12-selection-bit scenario separates the unchanged organizer preparation/Givens
price from the not-yet-built different-shape ANGLE. Hold the R29 metric
champion's emitted 11,115 T/pass and ANGLE Q122, J5, b7, and use effective
normalization 56 as a labeled scenario. At nearby row and channel budgets:

| R / B / C | Rows | Channels | Scored qubits | Cost scenario (M) |
|---|---:|---:|---:|---:|
| 33 / 69 / 24 | 2,277 | 792 | 409 | 675.324 |
| 36 / 64 / 22 | 2,304 | 792 | 393 | 648.092 |
| 35 / 64 / 23 | 2,240 | 805 | 393 | 649.654 |
| 32 / 72 / 25 | 2,304 | 800 | 408 | 674.930 |
| 30 / 76 / 26 | 2,280 | 780 | 408 | 672.805 |
| 28 / 81 / 28 | 2,268 | 784 | 409 | 693.373 |

These are scenario prices, not observed normalization, lower bounds, or
chemistry estimates for different shapes. For example, 36/64/22 preserves
the count of fitted channels and avoids the B>64 workspace cliff, but has more
group boundaries. It needs distinct chemistry rather than copied coefficients.

## Tested 30/76/26 regrouping

Retire the three groups with the smallest local Gram contribution. Keep all
physical rows by distributing their 207 words into seven additional slots per
retained group, with three duplicates. Same tree, bit width, approximate
total address count, actual orbital subspace, and five coefficient refit
sweeps. Compare deterministic random assignment with assignment guided by
cross-residual affinity to each retained group. Compute exact decoded E2
and static bills of the resulting *actual* word tables, without claiming E1,
normalization or full verifier scores.

| Shape and transport | E2 (Ha) | Static ANGLE T/pass |
|---|---:|---:|
| Original 33/69/24 matched coefficient refit | 0.117323498 | 11,119 |
| 30/76/26 randomized row transport | 0.163023499 | 11,159 |
| 30/76/26 coupling-routed row transport | 0.167364449 | 11,151 |

Neither regrouping beats the original. The tested affinity rises by
construction, but does not capture how the whole constrained PSD fit will
reallocate lost group components. With the union of physical rays held,
this failure distinguishes grouping/channel allocation from total span.
The cheaper-looking static shape alone is **not** a substitute for actually
training the new group geometry. Prefer R36/B64/C22 as a separate matched
future branch if there is capacity, rather than polishing this negative arm.

```sh
python shape_budget.py "$R29_METRIC_EXACT" shape-budget.json
python retire_groups.py "$S14" "$R29_METRIC_RAW" "$OUT/regroup" --sweeps 5
```

[Shape scenario ledger](shape-budget.json) · [Matched actual-word regroup receipt](retire-groups.json)
