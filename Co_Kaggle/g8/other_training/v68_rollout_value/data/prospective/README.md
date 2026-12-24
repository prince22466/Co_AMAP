# Prospective next-opening pilot (separate from the 64 archived pairs)

Five simulator case-days, frozen in [the collection manifest](../../collector/pilot_panel.tsv) before looking at outcomes. On each, every eligible sampled normal-cooling action is included if it changed the gateway command and passed paired replay checks. This is first-action counterfactual data using unchanged V68 continuation, not a repeatedly deployed learned controller. The split is by complete case, never by row.

| Case | Building / weather strip | Role | Attempts / different commands | Valid next-opening targets |
| --- | --- | --- | ---: | ---: |
| fp1 | 1/phoenix_5 | fit | 4 / 4 | 4 |
| fa2 | 2/atlanta_3 | fit | 5 / 5 | 5 |
| ks1 | 1/singapore_8 | known layout, unseen city | 2 / 2 | 2 |
| up5 | 5/phoenix_1 | unseen layout, known city | 3 / 3 | 3 |
| us8 | 8/singapore_7 | unseen layout and city | 3 / 3 | 3 |

**17 pairs: 9 train, 8 held out; 17 with observed next-opening follow-through.** Each no-intervention fork matched the unbranched parent through the fixed end (4,476 baseline replay ticks across interventions; these windows overlap). Both arms matched the entire per-zone occupancy and timestamp path. See [absolute sums and checks per intervention](receipts/). The seven receipt components, in order, are weighted energy cost, weighted carbon, weighted discomfort, electric kWh, gas kWh, cold occupied room-steps and hot occupied room-steps.

`adv_opening` includes the whole remaining window, from a single changed first action through the fixed end (10:05 the following morning), not just an hour of recovery. The first occupied tick on a later day follows at least an hour of measured vacancy and must precede the end by at least 12 ticks, counting that opening tick. `reset_at` is the simulator's verified reset, joined from each case's `actual_start` (which must match the preregistered start). No episodes, cases, first actions or unfavorable outcomes were replaced. Normalized labels have the same three-component definition as [the archive](../README.md); see [the collector](../../collector/) for feature order, branch selection and other limits.

**Reproduce / audit** (from the directory containing `train.py`):
```bash
python collector/check_panel.py data/prospective
python train.py --data data/prospective/pairs.jsonl --known-layout-case ks1 --out results/prospective
# Simulator reproduction (slow, in a new directory):
python collector/run_panel.py --repo "$(git rev-parse --show-toplevel)" --out /tmp/next-opening-replay
python collector/check_panel.py /tmp/next-opening-replay
```

Local provenance: same repo base and V68 notebook as the archived pilot. [Runtime environment](environment.json) lists CPython version, all organizer pins (null if not installed locally), actual versions and the installed transitive dependency closure, including the locally used headless OpenCV. This is **local simulator evidence, not official verification with every pinned dependency**. With an isolated Linux CPython 3.12 environment, the recorded local package set can be reconstructed using:

```bash
python -c 'import json; d=json.load(open("data/prospective/environment.json")); print("\n".join(f"{k}=={v}" for k,v in d["resolved_simulator_dependency_versions"].items()))' > /tmp/prospective-runtime.txt
python -m pip install -r /tmp/prospective-runtime.txt
```

One case per test cohort cannot establish generalization; the two Singapore test cases can share weather exposure with each other, not with any train case. There is no independently held-out known-layout/known-city case here. No heating, other candidate families, full 30-day deployment or worst-room safety proof. Keep V68 as the deployed default.

**Reproducibility and safety smoke (not another row):** the [first Phoenix training pair](safety_smoke.json) was independently replayed with the optional `--safety-details` flag. Its seven features, 50-minute/four-hour/next-opening targets and every absolute component total exactly matched the original. It recorded 18 hot occupied room-steps for each arm in the first opening hour, with worst hot excursions 0.529 K (V68) and 0.528 K (challenger). The other cases did not record worst-room severity; this one training repeat cannot satisfy the safety gate.
