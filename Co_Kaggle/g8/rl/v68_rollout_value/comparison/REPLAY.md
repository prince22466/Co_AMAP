# Recover V68's original score from the same prospective panel

`replay_original.py` reproduces the *incumbent* trajectories only. No new intervention, future truth, or changed controller decision enters the score calculation, and no archived label is overwritten. Before exporting, it matches all sampled case/tick/AHU/template keys and all seven input features; it compares gateway actions at every step with a pristine instance of the pinned V68 notebook, and verifies all seven absolute incumbent outcome sums (50 min, 4 h, next opening) and timestamps against the earlier receipts. These are replay checks, not new counterfactual branches. The prior collector already supplied the actual challenger outcomes.

## Score definition

The original V68 `_rollout_score()` returns one scalar per candidate: the maximum (worst cost) over its two modeled uncertainty corners **after** adding its terminal thermal value, or infinity if infeasible. These are **AHU-specific modeled proxy costs**, not the measured competition's total building score. Their finite original values are captured without rescaling:

- `score_incumbent`: robust predicted score of the **actually emitted V68** candidate after minimum-gain and fallback checks;
- `score_challenger`: robust predicted score of the same sampled alternative for which a true paired outcome is available;
- `score_reference_p10`: the score of candidate index 0 (V68 planning reference); null when nonfinite;
- indices, raw argmin, minimum gain fraction, and fallback decision: distinguish the score's ordering from the final controller's choice;
- each candidate's `*_parts`: operating proxy and signed terminal proxy at the **same corner** that maximizes their combined cost, and arrays of operating and total cost at both corners. The terminal amount is recovered as total minus operating and therefore has ordinary floating-point subtraction roundoff. We do not add separately maximized operating and terminal quantities, since those maxima may come from different corners;
- `x` contains the exact previously captured seven decision-time features and is verified against the frozen dataset.

`score_challenger_minus_incumbent < 0` means the alternative looks cheaper under the original modeled scalar; it does not by itself mean V68's minimum-gain checks will choose it. Only finite original feasible alternatives in normal pure-cooling contexts enter this comparison. The raw scalar has no direct decomposition into measured whole-building energy-cost, carbon and discomfort labels; total-rank comparison and calibration are separate from replay.

## Reproduce

Use the CPU Linux/Python environment described in [the prospective data provenance](../data/prospective/README.md), the same repository sources, and the same pinned V68 notebook. The manifest runner launches a new process per case. From the project directory containing `train.py`:

```bash
python comparison/run_replay.py --repo "$(git rev-parse --show-toplevel)" --out /tmp/rollout-score-replay
python -m unittest discover -s comparison -p test_replay.py
```

The output contains the five per-case captures, with a combined `original_scores.jsonl` in original manifest order and `replay_receipts.json` with SHA-256 references to both the input pairs and the input case receipts. The bundled records retain the combined score file and five joined replay receipts (no duplicated per-case score files). All 17 captures passed: 1,560 pristine gateway-action matches and 4,476 exact overlapping baseline-horizon ticks. The installed runtime metadata was checked against the prospective environment snapshot. This replay needs the original installed runtime package versions. The collector's preserved environment metadata uses headless OpenCV and other local versions, not every official organizer pin. The capture is intentionally offline; V68's source and live submission remain unchanged.
