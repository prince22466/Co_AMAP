# Campaign 7 — native-only pre-outcome census

Large recorded menu streams are stored in checked gzip parts. From the project root run `python residual/campaign7/unpack_artifacts.py` before using data links or reproducing calibration. See [artifact manifest](artifacts.json).

All four predeclared short native prefixes passed pristine V68 action
and original legal candidate-selection/command projection checks.
No changed policy, gradient perturbation, line search or blind case was
executed in this phase.

| Case | Pristine prefix ticks | Normal feasible native menu observations | Distinct active menu ticks |
|---|---:|---:|---:|
| wg11 | 51 | 7 | 6 |
| wg26 | 48 | 205 | 24 |
| wg45 | 60 | 0 | 0 |
| wg78 | 60 | 79 | 24 |
| **Total** | **219** | **291** | **54** |

The fixed wg45 interval contained no eligible normal MPC decision menu.
This is a genuine zero-opportunity observation on the chosen case-day,
not evidence that the full building used no energy. It is not replaced,
shifted to a different interval, or assigned fabricated menu features.
All four case receipts are preserved.

[Exact census data](data/census/index.json) contains the original V68
native finite menu costs, causal projected feature vectors, actual native
candidate index, original minimum-gain fraction and proposed command
aliases for the nonempty cases. The allowlisted combined menu stream
`all_menus.jsonl` is SHA-256
`844b83a6b8fecb46a2e984692bc64e036f6a08334d12bffc918e942389f5cf38`.
It has no reward, meter, occupancy-truth or alternative outcome labels.
The separate native prefix trace files are retained **only** for exact
repeatability of any later matched gradient trial. Perturbation calibration
may read the menus and verified counts, not reward traces.
