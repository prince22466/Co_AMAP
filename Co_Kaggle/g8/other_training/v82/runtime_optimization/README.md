# V82 runtime optimization (January 1, 2027)

The V82 notebook under submissions is the exact executable validated here. Only Markdown changed. This is a runtime optimization of the existing promoted V82, not a new loss-minimizing controller. V81 unchanged.

## Matched physical results

| Scenario / variant | Matched steps | Status | Baseline controller ms | Candidate controller ms | Speedup |
|---|---:|---|---:|---:|---:|
| sg7_combined | 4,109 | complete | 57.51 | 40.40 | 1.42× |
| sg7_final | 4,109 | complete | 57.51 | 42.85 | 1.34× |
| sg4_30day | 8,640 | complete | 199.53 | 89.23 | 2.24× |
| fairbanks2_prefix | 864 | complete | 215.51 | 99.44 | 2.17× |

All commands and per-step loss components were identical on every reported matched step. Singapore 7 final mean loss 0.005327319594840169.

79-room candidate full episode: 1459.49 s inclusive (168.92 ms/step all-in locally); controller mean 89.23 ms; remaining measured local overhead 79.70 ms/step, including startup, simulator and recorder. If baseline complete, inclusive elapsed 2427.0980711480006 s. Timing is local, with overlapping jobs and different scenarios. This does not predict Kaggle hardware or what simulator overhead counts toward its deadline.

## Implementation

- Vectorized and bounded sparse network topology cache; same costs, constraints and variables.
- Optional Numba successive shortest augmenting path solver uses unchanged integral LP objective. Feasibility and residual complementary-slackness certificate; deterministic shape/work gate and native HiGHS LP fallback. No fast-math. Unavailable/broken Numba uses native paths; exceptions disable repeated compiler attempts. Degenerate optimal solutions may differ on untested states; measured command parity is empirical.
- Eliminate ranking interpolation when common support mathematically impossible; independent room-wise evaluation otherwise.
- Optional frozen-tree kernel checked for exact numeric equality before use, native fallback.
- Transactional copy shares immutable flow histories, copies mutable latest state. Avoid unused estimator computation when raw-only mode selected.
- Compute only needed aggregate-conditioning coefficient band, no probability truncation. Limit nested numeric worker pools.

## Rebuild

Retrieve the frozen V82 notebook from commit 6675a14cd49fc25ade78bd4c8b4ee2dccb1627bd. In source/, run:

    python build_runtime.py --base /path/to/frozen-v82.ipynb --out final_network.ipynb --parts threads network rank tree copy raw cond

The exact experimental notebook SHA is b3b5b645b8b56ea66915f2d61c8b08a4dd1ccba76d73396d3e4a510060281d2c. The promoted SHA is ba47ad75981bc155127c601777c15f465b86845be6545ec9b37ea14f1ab809de. The one-line Markdown promotion is recorded in the receipt. Test files are preserved as executed; the helper-extraction script can restore their original frozen-module fixtures. Local physical harness uses the previously pinned competition simulator and approved compute inventory; do not copy private traces into this archive.

## Limitations

No Kaggle job or merge. No claim that V82 is guaranteed to complete within the official nine-hour hosted budget; exact V81 timeout class is not yet known. No hidden target readings, labels, recorded commands, or loss row archives are published.
