# V74 mechanism diagnostic: oracle urgency on unchanged V73 soft readiness

**Known FIT diagnostic only, never a live controller.** We hold the V73 causal
planner's admission/support gates, static mapping, native target adjustment
(≤0.1 K), V71 tank safety and shared MPC dispatch fixed. Only after the usual
causal urgency calculation succeeds, an evaluator substitutes already-recorded
exact same-day future room occupancy in the two urgency terms: the action-aligned
13-bin profile and the +60-minute (55–60 min) marginal. The old V72 learned
vacancy admission and current-count inference remain unchanged. Actual new
sensor/action histories feed each arm independently. The privileged oracle is a
local evaluator hook, not coded into either submitted notebook; no raw occupancy
tape or action/temperature/reward trace is distributed.

Protocol fixed before runs: `protocol_v74.json` SHA-256
`2050a7382449c3b7729d3fc773cca0e68b60d927524dd06e1e285f1b4a74c7dd`.
Same four FIT cases, 2,592 decisions each (nine days), exact corrected V73 SHA
`fad90ee364ac35ef9a73a31cf62d03eea8a44a9da67902b1cb5e83ee34640ae2`.
One instrumented causal-parity case plus 10,368 oracle-soft scored steps. Exact
parity over 2,592 decisions matched all prior receipt fields (excluding scope,
wall time and instrumentation counters) and private room arrays. Actual room
occupancy and official reward interval confirmed in every oracle run. Each
case's oracle substitute count can include speculative actor calls; selected
supported and target-step counts are reported separately.

| Arm | Mean actual normalized loss | Weighted energy | Weighted carbon | Weighted discomfort |
|---|---:|---:|---:|---:|
| V72 | .01152725579 | .00396544703 | .00560163699 | .00196017177 |
| Corrected V73 | .01152931336 | .00396883291 | .00560674822 | .00195373222 |
| Oracle-soft V73 | .01150679405 | .00396732330 | .00560493733 | .00193453341 |

- Oracle-soft vs causal V73: loss **−0.19532%**, energy −0.03804%, carbon
  −0.03230%, discomfort −0.98267%. 1,920 changed action decisions and 904 target
  steps. Phoenix04 mean loss −1.074%; Fairbanks01 −0.02455%, Phoenix05 +0.00140%,
  Singapore07 −0.31189%.
- Oracle-soft vs V72: loss −0.17751%, energy **+0.04732%**, carbon **+0.05892%**,
  discomfort −1.30797%. No new >2 K occupied crossings in this diagnostic, and
  the two earlier Phoenix04 >2 K regressions are gone. Nevertheless some actual
  occupied deviations increase (largest paired increase 0.11349 K vs V72 and
  0.09247 K vs V73). This is not a joint performance gate pass or safety guarantee.
- The oracle-soft experiment changes only the readiness signal under existing
  causal support and restricted in-service target mechanism. It does NOT remove
  the support/cold-start gate, solve a full-day optimization, change vacancy
  admission, or emulate the earlier rolling true-occupancy scheduler. The
  different nine-day horizon versus the five-day rolling-oracle study also
  prevents direct arithmetic attribution of the 16.33% gain. This experiment
  shows that improving the forecast signal alone within this restricted branch
  is insufficient on these known cases. It is not a mathematical upper bound on
  what a perfect occupancy predictor or a better policy could achieve.

`aggregate.json` includes exact paired score/meter and material occupied-tail
summaries with verified same occupancy, no added storage faults and all per-case
results; no raw data. No model fitted, tuned, promoted or submitted.

## Reproduction

Use an isolated local diagnostic directory. Copy this directory's four source /
protocol / aggregate files plus the following unchanged support files from
`other_training/v73`: `v73_eval.py`, `v73_metrics.py`, `v73_model.py`,
`tail_detail.py`, `protocol.json`, `soft_protocol.json`, exact reviewed fixture
`submission-nb - Version 73.ipynb` and its `.build.json`. Obtain separately
authorized original known-FIT scenario/index assets and exact corrected V71/V72
notebooks (hashes in V73 README). Do not use any independent or hidden evaluated
scenarios. Run the fixed cases:

```bash
python diagnostic.py --repo "$REPO" --fit-index "$FIT_INDEX" --v71 "$V71" --v72 "$V72" --case tr-count01 --arm v73 --out tr-count01-v73.json
for CASE in tr-count{01,04,05,07}; do
  python diagnostic.py --repo "$REPO" --fit-index "$FIT_INDEX" --v71 "$V71" --v72 "$V72" --case "$CASE" --arm oracle_soft --out "$CASE-oracle_soft.json"
done
python summarize_diagnostic.py --reviewed-v73 "$REVIEWED_V73_RECEIPTS" --v72-archive "$V72_RECEIPTS"
```

The latter compares private local original and reviewed receipts. Keep all raw
`*-oracle_soft.json`, `*-v73.json` and private NPZ local. The aggregate-only
summary preserves the prior exact case alignment and produces the recorded
`aggregate.json` byte-identically.
