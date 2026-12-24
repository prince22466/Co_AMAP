# Common-state action-ranking training campaign

This campaign is separate from the 23 initial broad 50-minute samples and the three independently held-out mixed samples. It deliberately increases **choice coverage at the same state** so a learned value/ranking model can see several actual alternatives and a shared incumbent control, instead of learning from a different weather/building/clock context for every action.

## Fixed design

[manifest.tsv](manifest.tsv) contains 12 fitting case-days crossing four training layouts (1, 2, 4, 7) with Fairbanks, Atlanta and Phoenix; six fresh held-out case-days cover known layout/new city, unseen layout/known city, and unseen layout/new city. These dates and samples are new for this campaign. Return labels from a holdout cannot be used for tuning or training. A familiar building can occur in an intentional known-layout evaluation, but weather-strip IDs and same-city time intervals are disjoint between campaign splits. Building and city identity is metadata only; neither is an input to a deployed model.

At each case's first up to three normal non-neutral native MPC states, separated by at least 15 ticks, enumerate finite legal candidates distinct from the chosen incumbent. Sample up to four from different candidate families using a dedicated seeded RNG, with family-uniform traversal and within-family shuffling. If fewer distinct families are available sample additional distinct templates from those remaining. No actual outcome is used. **The sampler is for supervised training data only, not a control heuristic.** Weather/date/seed, quotas, state eligibility and sampling are fixed prospectively. Retain all zero-activation cases and failed runs; do not replace them with favorable alternatives.

Every state receives **one exact no-change control fork** and one fork for each sampled candidate, all running for exactly 10 native five-minute steps. Override only the candidate index on the first offline intervention; V68 then proceeds normally using its own resulting observation and online adaptation. Original physical feasibility, action validation and emergency checks remain active in candidate generation. Verify:
- entire no-change control equals the pristine parent baseline; per-zone occupancy and timestamps match every challenger;
- actual first-action gateway hashes differ from both incumbent and other retained challengers; explicit attempt records preserve no-ops and duplicate commands;
- all retained alternatives share exactly the same incumbent outcome totals and captured state identity;
- proxy score and its operating/terminal decomposition come from the original robust worst-total corner, and causal features match the earlier rich residual schema.

A model should weight/group by whole decision state and layout/case, not count multiple alternatives sharing one baseline as independent buildings. Input features remain the continuous native context and prospective action differences. Multiple true labels can compare native candidates within a common state; all are single first-action measurements (50 min). The original proxy still includes a modeled longer-term thermal term, so model accuracy and deployed policy performance are different questions. This campaign supplies no 4-hour or opening labels and does not resolve rebound concerns.

## Reproduce

From the project directory containing `train.py`:

```bash
python residual/campaign2/run_campaign.py --repo "$(git rev-parse --show-toplevel)" --workers 4 --out /tmp/campaign2-replay
python -m unittest discover -s residual/campaign2 -p test_campaign.py
```

This uses the prior CPU Linux simulator installation. The runner caps independent case process concurrency, writes distinct caches and case logs, records exit status for all cases, and fails closed on any simulation/audit failure.

Schema additions over the previous panel: `state_id` = case:tick:AHU, `candidate_id` = original native challenger index, `state_alt_count` = number of unique gateway alternatives actually retained from that state. Each state receipt enumerates eligible native indices, selected templates, capture seed, all attempts/statuses, incumbent gateway and post-step observation hashes, matched-control steps and common incumbent outcome sums. State IDs tie labels to the exact forked parent snapshot; these IDs are not neural inputs. `score_incumbent`, `score_challenger`, same-corner score parts, `features`, legacy seven-feature `x`, three weighted `adv_10` targets and cold/hot-step differences retain their previous meaning.
