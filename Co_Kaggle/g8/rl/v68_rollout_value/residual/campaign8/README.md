# Campaign 8 — direct paired 50-minute action-value contrasts

Exact paired feature data, model, and measured audit traces are stored in checked ZIP parts. From the project root run `python residual/campaign8/unpack_artifacts.py` before using data/model links or reproducing the runs. See [artifact manifest](artifacts.json).

Research-only. This is a new bounded isolated critic experiment. C6's
factual absolute-return model and its prior forecast-domain representation
are frozen; C8 learns the **matched challenger-versus-incumbent
difference directly**, with that frozen prior as a comparator/residual
input rather than simply subtracting two separately fitted absolute
returns. No previous held-out labels enter fitting. No new controller,
building-specific handcrafted action, or end-to-end RL claim.

## Locked cases and sampling before outcomes

The [manifest](manifest.tsv) contains ten new development case-days and
eight independent holdout case-days. Six development layouts include
stock 1/2/4/7 and official generated dev layouts 701/702. Holdout cohorts
cover known layout/unseen city, unseen layout/known city, stock unseen
layout and city, plus two **never-simulated** official generated geometries
(903/905 from the prior generator-only screen, not the previously simulated
904 or 906). They have disjoint dates and no label use in previous fits.
All dates are unique among C8 cases *and globally absent from earlier
manifests*, including unrun C7 reservations. Source hashes are locked
before any simulator run. The two large blind procedural geometries run
one at a time after the stock cases, independent of outcomes.

One prospective smoke case is **p8p26** (stock Phoenix layout2) from the
locked development manifest, selected before any C8 outcome to exercise
the normal candidate menu/short replay in a cooling climate. A successful
smoke becomes the exact original case receipt; never replace the case.
No full batch before smoke parity review and authorization.

Each case's short native prefix is a separate **passive menu census**. V68's
original parent is checked against pristine V68 at every step.
Four equal contiguous disjoint tick strata span [8, probe_steps), chosen
before outcomes (34 ticks for 144-step prefixes; 30 for 128-step prefixes).
Only normal non-warning states with a finite emitted action and an
actually proposed-distinct finite alternative menu are eligible. No reward,
future occupancy, C6 model prediction or eventual outcome is read by the
state sampler. In each stratum choose one eligible tick uniformly, then
one eligible AHU menu uniformly at that tick, using a private seeded
random stream. Record both denominators and conditional inclusion
probability. A genuinely empty stratum remains empty (no padded rows,
replacement state, case, or city).

At each sampled common state, retain the native-best distinct challenger
sorted by native score/index (mandatory), and among the remaining
unique proposed challengers sample one uniform low-half and one uniform
high-half candidate; if fewer than three distinct alternatives exist use
all available, recording conditional probabilities. Never replace a
candidate whose eventual gateway command projects to the incumbent
or another sampled challenger. Log every attempted proposal and actual
duplicate/no-op. No post-outcome candidate choice.

The second native pass replays exactly the same fixed reset, occupancy/
convection RNG seed, and census native prefix; it checks the entire
native census availability/score menus and pristine parent trajectory
byte-for-byte. At each preselected (tick, AHU) fork one exactly unchanged
control and each sampled candidate. A fork makes only its first decision
different, then all subsequent decisions follow V68's own causal
feedback. Each child terminates after precisely ten completed 5-minute
ticks **including the final room-tail audit**. No long horizon label is
invented. Score/meter traces are matched by exact occupancy hash and
timestamps; matching available gateway outdoor/schedule sensors and
actual distinct first actions are checked. Candidate projection and
native feasibility unchanged. At most 216 fresh matched alternatives
(120 development/96 blind), with actual retained counts reported including
empty strata/duplicate/no-op. No earlier held-out labels are read.

## Model-facing rows and actual outcomes

Each pair uses the identical C6 causal schema, with incumbent and
challenger full four arrays and the corresponding exact incumbent_X
and challenger_X 243-dimensional float64 vectors, in pinned C6
feature_archive.feature_names() order. The C6 remaining_steps feature
continues to mean the **known clock countdown to the next-calendar-day
10:05 cutoff**, not C8's short capture length. This preserves the frozen
C6 factual prior's feature-domain contract. No realized future sensor
or occupancy/meter is a model input. Building, city, scenario/date,
candidate template and state identifiers are provenance only.

Actual outcome_receipt.outcome_10 contains measured seven-component
absolute sums (weighted energy cost, carbon, discomfort; raw electric
and gas kWh; all-building occupied cold/hot room steps), absolute
component differences and shared measured incumbent total. adv_10
is defined only when the measured denominator is positive; zero denominator
keeps actual absolute labels but has no normalized qualification.
Each real arm also contains observed full-building worst occupied cold/hot
excursions over all ten actual ticks. Candidate role labels and shared
state identity exactly match C6 conventions. immediate, tail_10,
total_10 are actual measured component vectors; 48-step and fixed-end
returns explicitly null, not extrapolated. Model fitting uses measured
absolute paired differences and common causal state/C6 prior; reporting
also uses shared-incumbent normalization. No future measured baseline
total enters features.

The short 50-minute performance test is separate from long return and
full-controller acceptance. A direct better ranking or predictive error
is not sufficient for changing control. Freeze all training choices,
calibration, uncertainty, and safety acceptance before any blind census
or fork. All cases remain complete receipts even if no retained pair.
Runtime is bounded by the short census/replay and short arms; 3–4 stock
workers, one procedural geometry alone. Save each exact whole-case receipt;
resume interrupted case only, never partial arms.

## Prospectively fixed delayed verification (not executed yet)

[followthrough.tsv](followthrough.tsv) fixes stratum #1 (zero-based)
on four designated independent blind layouts spanning cold/warm and
new geometry. If the future frozen direct critic qualifies in its short
pilot, use its frozen guarded choice among the already sampled native menu
options on that stratum; native/no-op if it abstains. If the stratum
was empty retain this fact, no replacement. Do not select by actual
short outcome. Reproduce the exact short first-action trace/label and
feature identity, extend *only* its matched first action with V68
feedback through fixed next-day 10:05, verify next opening/occupied room
safety, raw kWh and cumulative measured E/C/D. This is a separately
prospective delayed-return verification of the same selected action,
not an independent new short test. No production controller promotion
without separate full paired 8,640-tick feedback episodes and
unchanged legal constraints.

## Reproduction and data audit

Use the original pinned C6 notebook/feature archive, stock data and
recreated official generated roots; the source lock independently hashes
all scenario files, the underlying city weather CSV and building/weather
YAML. Example in the research project root:

```bash
python residual/campaign8/run_campaign.py --repo /path/to/Co_AMAP \
  --stock /path/to/Co_AMAP/Co_Kaggle/g8/competition_material/Data \
  --campaign4-data /path/to/campaign4-generated-data \
  --campaign5-data /path/to/campaign5-generated-data \
  --out /tmp/c8 --split train --case-only p8p26 --workers 1
```

Remove the case-only option only after the actual smoke is verified to run
the remaining nine development cases. The native census and sampled
replay have separate atomic receipts in each case directory. Resume only
an incomplete stage; exact complete receipts are reverified and reused.
Holdout requires the same command with the holdout split and the exact
frozen paired model file (frozen-model argument); this never automatically
selects a policy or proceeds to any later phase.

The compact release retains every actual model-facing pair row, and exact
lossless compressed raw traces and case receipts. To independently audit
a released split (after unpacking any repository transport parts):

```bash
python residual/campaign8/stage_data.py --split train \
  --out residual/campaign8/data/train --audit-only
```

This reconstructs case-specific pair files as exact subsets of the
canonical JSONL, verifies every decoded trace digest, the census plans,
full native prefix and matched no-change replay, every actual 10-step
reward/physical meter and building safety receipt, and exact 243-feature
vectors. No model is fit. See DATA_RESULTS.md and the separate model
evaluation report for the measured results.
