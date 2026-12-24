# Active development acquisition with fresh, model-independent evaluation
 
Large experiment artifacts are stored as checked gzip parts. From the project root, run `python residual/campaign4/unpack_artifacts.py` before using data/model/report links or reproducing the runs. See [artifact manifest](artifacts.json). 

The purpose is to address scarce positive **actual** training labels through more informative development-only simulator interventions, not to ship a hand-designed policy. The existing V68 candidate generator, physics, feasibility rules, emergency logic and live controller are unchanged. Campaign4 uses the same matched common-state fork collector and ragged per-room observation schema from Campaign2/3. Every target is a real 50-minute first-action native simulator difference with V68 continuation; never call these controller episode outcomes.

## Fixed panel and genuinely additional public-procedure layouts

[manifest.tsv](manifest.tsv) contains 12 fitting case-days (eight stock + four newly generated) and ten untouched test case-days (six stock + four generated), with new weather exposures disjoint from earlier campaigns. The fitting layouts include stock 1/2/4/7 and the public organizer's procedural seeds **701 and 702**. The test layouts include separate stock transfer strata and independent public-procedure seeds **801 and 802**, as well as a genuinely new weather city, Minneapolis. These are **locally generated official-procedure configurations, not the hidden competition's layouts**.

The organizer's supplied floor generator explicitly supports additional samples from its own geometry/material distribution. We copied the stock simulator Data directory to a fresh isolated output tree, ran the official floor generator with all four fixed seeds in one batch (for stratified materials) and default ranges, and generated eight fixed building/weather pairs with the shipped scenario generator and real recorded weather. All eight generated scenario file hashes reproduced byte-for-byte in an independent second fresh Data copy. [Generation receipts](generation/generated_scenarios.json), [actual generated building YAMLs](generation/buildings/), and [the preparation script](prepare_data.py) record exact seeds, official source pins and config/array hashes. Original source and original stock scenarios are untouched. The larger generated grids use a local two-slot memory bound (the largest seed consumes both) during collection; this changes execution concurrency only.

## Acquisition plan (development only)

The Campaign3 frozen trained room-aware **material-joint listwise classifier**, exact SHA256 `4cca56f957302a7b64a53f4aab5707b177ba15881046a0dbc2f3de8b4b3e2caf`, scores causal features from every distinct finite feasible alternative. This is a fixed acquisition proposal model, not deployed control; no new model is updated while acquiring these data. Probability of any alternative class is computed with stable softmax over the full finite distinct native menu and the incumbent class at logit zero. Because the model was fitted to sampled smaller menus, these probabilities are heuristic acquisition preferences, **not calibrated safety probabilities**.

At eligible normal non-neutral V68 decisions after warmup and at least 15 ticks from the last accepted state:

- Development has two random-coverage slots and three active-probability slots per case. Conditional random-coverage Bernoulli probability is 0.30 while its quota remains. If the random draw rejects, a separate active draw accepts with the frozen model's probability of any alternative class while its quota remains.
- A random-coverage accepted state always includes the lowest-native-score finite distinct challenger, then seeded family-stratified random alternatives.
- An active accepted state always includes the same native best challenger, then highest remaining learned logit and strongest remaining model/native rank-disagreement alternative, plus seeded family-stratified random coverage if space remains. No actual reward is involved in this selection. The native best is a *sampled competitor*, never hard-wired as the best action of a learned/deployed controller.
- Each locked test process **does not load or invoke the learned model**. It accepts eligible states through a fixed independent 0.35 Bernoulli coverage draw, up to four states per case; selection always includes native best then seeded random-family alternatives, never active scores or measured outcomes.
- The private per-state RNG seed is distinct from plant occupancy/convection RNG. Each state retains the original emitted V68 index, all eligible native menu indices, complete distinct sorted native score vector, selected alternative identities, per-candidate source/rank, conditional acceptance probabilities/draws and full active fit classifier preferences. The state probability is conditional on eligibility/remaining quota/spacing, not marginal inverse-propensity weight across the episode. Candidate inclusion is not a simple uniform row inclusion probability, particularly with native mandatory and family stratification.

The `acquisition_kind`, `proposal_source`, frozen preference scores/probabilities, and generator seed/layout/city IDs are **provenance metadata only**, not inference features. The full native menu raw score distribution is a causal decision context; it is not the selected active shortlist. Some finite projected alternatives can produce identical first gateway actions; those attempts, including a native-best no-op, are logged but not treated as distinct labels. Preserve every zero-case/failure and never replace them after seeing outcomes.

## Receipts and limits

One exact unchanged control fork per state, one fork per selected challenger, and ten native 5-minute steps per branch. Compare every parent action to pristine V68; no-change matches the parent including reward, obs, action, timestamps and per-zone occupancy. Changed arms must share occupancy/timestamps. All 42 aligned causal per-room arrays, masks, thermal identities and shared incumbent features remain subject to the earlier room audit. The new assembler also verifies full-menu native rank/score ordering, acquisition conditional probabilities and actual draws, logged proposal-source provenance, and no active learned model lookup in heldout receipts.

Only 50-minute targets are collected in this campaign. The [longer follow-through plan](followthrough_plan.tsv) was fixed alongside the main capture and identifies the **first** accepted state and two initial candidate sources in selected independent test cases, irrespective of measured savings. A future longer replay must validate those exact inputs and same-date opening/timestamps and require sufficient next-opening measured exposure; skipped/ineligible states remain recorded. The first planned stock case au55 has now been [measured separately](followthrough/), while the two generated long cases remain unrun. None of the long measurements is included in the short labels; no post-outcome winner cherry-picking or promotion claim.

## Reproduce

From the project directory containing `train.py`, use the pinned local Linux CPU simulator environment from Campaign3:

```bash
ROOT="$(git rev-parse --show-toplevel)"
python residual/campaign4/prepare_data.py --repo "$ROOT" --out /tmp/official-layouts-replay --record /tmp/generated-hashes.json
python residual/campaign4/run_campaign.py --repo "$ROOT" --data-root /tmp/official-layouts-replay --workers 4 --out /tmp/active-campaign-replay
python -m unittest discover -s residual/campaign4 -p test_active.py
```

The runner validates the prepared generated scenario file hashes, limits independent case concurrency and fails closed on any planned case error; no initial campaign data are overwritten. Local simulator labels are not official hidden benchmark evaluation. Crossed-building training and a locked holdout report are necessary but not sufficient: longer reopening and full 8,640-step paired deployment would still be required.

After the complete short campaign is verified, an optional implementation of the long plan is available (run one case at a time because long procedural replay is costly):

```bash
python residual/campaign4/followthrough.py --repo "$ROOT" --data-root /tmp/official-layouts-replay --case gm11 --out /tmp/long-gm11
```

It reads the exact first accepted short-state receipt and the predeclared candidate sources, matches the original state/menu/action/50-minute component labels, and records the common fixed next-day endpoint, actual opening availability, 4-hour and (only when verified) longer labels with occupied-room cold/hot excursion and opening-hour diagnostics. See [the separately verified au55 replay](followthrough/) for the actual executed subset; the two generated long cases remain unmeasured.
