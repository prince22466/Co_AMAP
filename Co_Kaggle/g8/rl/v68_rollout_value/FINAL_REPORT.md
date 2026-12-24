# V68 rollout-score learning: final research handoff

**Status: research complete; keep V68 unchanged.** Eight distinct research
campaigns plus the initial archive comparison tested supervised, learned
ranking, correlated uncertainty, dense continuation values and direct
feedback-policy feasibility. None establishes a generalizable better
controller that saves both weighted energy cost and carbon without worse
comfort. No competition submission, V68 notebook change or production policy
is included.

## What was the question?

Hold `_build_candidates()`, `_advance()`, legal limits, emergency handling and
plant feedback fixed. Given causal observations, building context and the
native candidate menu, predict **actual simulator outcome differences** between
a challenger and the V68-emitted command. The primary isolated target is
50 minutes under a single changed first action followed by V68. Longer
follow-through to a fixed next-morning cutoff requires a separately measured
label. A repeated feedback policy has a different causal estimand.

Report three different baselines: original raw native ordering; original
scalar calibrated on development only for numeric error; and the emitted V68
action with its original gate. Also compare zero-difference and appropriate
learned baselines. Absolute physical energy and weighted score components are
distinct. Factual forecast accuracy, action-difference accuracy, rank and
regret, and realized controller gain are different criteria.

## Research index

Counts are within each campaign, not an additive count of independent
experiments. Replays that augment previous labels are explicitly identified in
the campaign receipts.

| Campaign | Distinct method | Measured result |
|---|---|---|
| [Initial archive and comparison](README.md) | Ridge on actual pair returns; native comparison | Not accepted; short-to-long transfer and discomfort errors |
| [1: residual/ranking](residual/README.md) | Contextual residual and cost-sensitive classification | Rank improved in a tiny panel; material joint gate failed |
| [2](residual/campaign2/MODEL_RESULTS.md) | Broader randomized shared-state panel, qualification | 199 alternatives; learned guard made zero switches |
| [3](residual/campaign3/MODEL_RESULTS.md) | Shared permutation-invariant room encoder | 305 alternatives; 24/30 rank classes vs unchanged V68 25/30; one ungated switch worsened discomfort |
| [4](residual/campaign4/MODEL_RESULTS.md) | New official-generated layouts, active acquisition, multi-task features | 369 alternatives; constant qualification probabilities, zero guarded switches |
| [5](residual/campaign5/MODEL_RESULTS.md) | Measured next-opening returns, correlated empirical residual law | 22 long pairs; opening regret −74.8% but ≈99% of reduction was from Phoenix; magnitude/resource/tail gates failed |
| [6](residual/campaign6/MODEL_RESULTS.md) | Dense factual one-step forecast plus continuation | 8,655 fit and 5,232 blind per-AHU factual rows, 24 actual pairs; narrow short numeric and long ranking wins, no safe material endpoint opportunity |
| [7](residual/campaign7/MODEL_RESULTS.md) | Direct repeated-feedback score shaping feasibility | 291 menus; all distinct prospective aliases in one layout, stopped before intervention and reward training |
| [8](residual/campaign8/MODEL_RESULTS.md) | Direct antisymmetric paired E/C/D contrasts, 243 causal features | 108 fit +90 untouched pairs, 36 +30 shared states; native numeric/rank/regret win on broad blind panel |

Every completed test preserves a separate freeze and source receipt; large
binary or JSON archives have an exact hash manifest and unpacker under each
campaign. Several cases were rerun after compute disconnects using the same
locked case and seed; partial traces are not counted as completed outcomes.

## Strongest positive evidence, and its limits

- C6's factual next-day total MAE fell 8.3% versus the observed-context
  baseline on six independent case-days. Its **50-minute candidate-difference
  MAE fell 30.4%** versus the train-calibrated V68 scalar (.021487→.014961),
  and rank moved 50.0%→52.8%. Its next-day rank rose 50%→75%, but estimated
  magnitude was 35.7× worse than the calibrated native baseline. The small
  paired panel did not support material safe changes. New-layout familiar-city
  factual prediction was worse.
- C6 held-out paired thermal contrast experiment (110 focal-zone points)
  measured first responsive sensor reading at t+2, and native `_advance()`
  forecast ΔT MAE was .02333 K vs .25609 K for a zero-contrast predictor.
  This supports keeping the existing thermal model for local contrasts; it
  does not establish that its long-horizon value model is accurate.
- C8 learned energy-cost contrast MAE .000440 vs zero .000549 (19.7% lower);
  carbon and discomfort error rose 40.4% and 4.24× respectively. The full
  absolute total-difference MAE was .002426 vs native .002017 and zero
  .001290. Raw native ranking was 77.43% vs learned 69.79%, with absolute
  regret worse. All three known/new layout-weather cohorts ranked worse.
  The C6 narrow gain did not generalize to this broader direct learner.
- Only 3 of 30 C8 blind menus contained strict material hindsight
  opportunities (7 alternatives, one state per menu), and the learned
  ungated rule found one, missing two. Its mean raw energy increased and
  normalized carbon/discomfort increased; its strict frozen guard abstained.
  This is evidence about the sampled menu, not a proof of global V68
  optimality.

## Why stop this loop?

The native baseline is strong and measured safe action differences are
rare and small, especially across unfamiliar geometry and weather.
Estimating two absolute long returns and subtracting them magnifies error;
learning their difference directly was tested, and did not solve sparse
carbon/discomfort outcomes. Short improvements can rebound or dilute over
long horizons. More training on an already-open blind panel would destroy
measurement independence. There is no validated safe learned controller to
promote, and the final predeclared follow-through and full-episode runs were
not authorized by the failed short gate.

## Suggested next research, separately scoped

Investigate `_build_candidates()` rather than merely tuning the scorer again.
Preserve existing native candidate families as fallbacks, and learn a shared
context-conditioned proposal distribution over legal continuous command
variations. Compare actual **strict joint oracle headroom and menu coverage**
against the unchanged V68 menu on a fresh locked development panel *before*
training the ranker or altering actuator constraints. Require candidate
diversity across cold, warm and mixed load, room-level safety, and meaningful
improvements across genuinely unseen layouts. Train the scorer and proposal
module separately first; evaluate any frozen combined policy on paired
next-opening and 8,640-step episodes with disjoint geometry/weather.
No city-specific manual tuning or hard-coded learned policies. This is a
recommended future research direction, not work performed or a score claim.
