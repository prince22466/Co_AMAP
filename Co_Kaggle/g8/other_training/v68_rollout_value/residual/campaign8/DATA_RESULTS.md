# Campaign 8 — measured data evidence

Exact paired feature data, model, and measured audit traces are stored in checked ZIP parts. From the project root run `python residual/campaign8/unpack_artifacts.py` before using data/model links or reproducing the runs. See [artifact manifest](artifacts.json).

All data are actual matched outcomes of the pinned local competition
simulator under V68, not physical-building telemetry or hidden competition
results. This is data-only reporting, not a learned model performance claim.

## Approved development smoke

The predeclared Phoenix layout2 case p8p26 was verified before starting
other development cases (~97 s in the cloud VM). Native census: 128
pristine checks, 592 legal native menus at 115 eligible ticks. Exact
replay: 137 pristine checks, full original 128-tick census prefix/menu
identity. Four independently sampled tick/AHU strata, 12 actual distinct
alternatives of 12 attempted, no gateway duplicate, 40 exact shared
no-change control ticks. Every branch includes its tenth completed
whole-building occupied-room audit. Every causal full row re-encodes
byte-exactly to the same 243-float64 representation.

One randomly sampled legal sync_cool alternative lowers 50-minute
weighted total loss 0.3101%, with weighted energy/cost, carbon and
discomfort all lower, raw electric+gas consumption down 0.01571 kWh and
no increased occupied-room cold/hot steps or worst excursion. Two
further joint alternatives are below the material threshold. This
demonstrates actual development opportunity, not a learned decision.
The original complete smoke receipt was reused verbatim in the final
development panel.

## All locked development cases

| Case | Sampled states | Actual alternatives | Empty strata |
|---|---:|---:|---:|
| p8f11 | 4 | 12 | 0 |
| p8a12 | 2 | 6 | 2 |
| p8f22 | 4 | 12 | 0 |
| p8p26 | 4 | 12 | 0 |
| p8a45 | 3 | 9 | 1 |
| p8p48 | 4 | 12 | 0 |
| p8f77 | 4 | 12 | 0 |
| p8p73 | 4 | 12 | 0 |
| p8g12 | 4 | 12 | 0 |
| p8g24 | 3 | 9 | 1 |
| **Total** | **36** | **108** | **4** |

All ten case-days, including generated dev layouts 701/702, reconcile
against the locked source/configuration/weather records. These are
independent sampled common states, not 108 independent buildings:
three candidate alternatives share each selected initial state. The
four empty strata remain recorded, not silently resampled. 108 actual
alternatives of 108 attempts; zero projected duplicate gateway commands
in this panel. Exact native census checks 1,376; native replay checks
1,466 (all census prefixes byte-identical); 360 shared no-change
control ticks. All actual 10-step component/physical meter records and
occupied-room safety summaries verified.

Of 108 fresh development pairs, 20 lower total weighted score, 14 reduce
both weighted energy cost and carbon without higher weighted discomfort,
and **two** (two sampled states on layouts1 and2) satisfy the predeclared
0.1% material threshold and stricter all-building occupied worst-room/
cold-hot step safety. The largest of these was prospectively sampled
Atlanta layout1 pulse_cool_0.90: total weighted loss −3.58425% over the
50-minute window, raw electric+gas consumption −0.06556 kWh, weighted
discomfort/room-tail measures unchanged. These are actual development
oracle opportunities, not a measured learned controller or aggregate
competition improvement.

## Release integrity

[Development summary](data/train/summary.json), [pair index](data/train/pair_index.json),
[trace compression checks](data/train/trace_artifacts.json) and
[coverage report](data/train/coverage_report.json) retain the full actual
causal model inputs and measured pair targets, state selection
probabilities, empty strata, exact parent traces and every matched
actual branch trace, including room safety, weather/occupancy path
checks, raw meters and scores. The canonical development pair JSONL
SHA is
`b6d14784ca8f74c1b3f0c826a8228f979715e8f904124c6befe48734581d30ad`.
The [independent release audit](data/train/release_audit.json) decodes
70 lossless trace artifacts, reconstructs exact per-case pair streams,
and verifies all 108 alternatives and 36 common states. No feature
quantization, no record dropping.

The C8 direct paired model was frozen on all ten development cases
before any blind census/fork. Its exact SHA-256 is
`674ea5e4c9c4fa435ed81bd979cfe6d77a9c60cb07f98eec9c4aece4a156409e`.
The eight prelocked blind case-days run under this frozen model digest
only; no post-test fit or tuning.

## All eight locked blind cases

The frozen model above was independently verified unchanged before and after
blind collection. All eight prospectively locked case-days, including
fresh generated geometries 903 and 905 (not previously simulated), are
complete. No blind results were used to fit or tune the model.

| Case | Sampled states | Actual alternatives | Empty strata |
|---|---:|---:|---:|
| p8k18 | 3 | 9 | 1 |
| p8k75 | 4 | 12 | 0 |
| p8u55 | 4 | 12 | 0 |
| p8u84 | 4 | 12 | 0 |
| p8d53 | 4 | 12 | 0 |
| p8s87 | 4 | 12 | 0 |
| p8g93 | 4 | 12 | 0 |
| p8g95 | 3 | 9 | 1 |
| **Total** | **30** | **90** | **2** |

All 90 attempted distinct legal alternatives survived exact projection,
matched full native/no-change replays, and trace/feature verification. The
30 common states each contribute three dependent alternatives; these are
not 90 independent buildings. Two empty strata remained empty, with no
resampling or substitutions; zero duplicated gateway actions. Exact
native census checks 1,104; native replay checks 1,176 including full
census-prefix identity; 300 matched no-change control ticks. Every actual
10-step E/C/D component, raw meter and occupied-room safety summary was
verified against its complete branch trace.

Data-only oracle headroom differs from predictive model performance:
28/90 lower total loss, 18/90 joint E/C lower with D no higher, eight
material joint alternatives (at least 0.1% lower loss) across four sampled
states. Requiring measured occupied cold/hot steps and worst-room
excursions not to rise leaves seven strict material alternatives on
three **shared states** across three layouts (stock 7 and 8, generated
0903). At Singapore layout8, `sat_296` lowers isolated 50-minute loss
by 3.67305%, raw electric+gas energy by 0.16956 kWh, occupied hot-room
steps by three, and worst hot-band excursion by 0.02432 K. At fresh
Minneapolis layout0903 one state has three strict material alternatives;
`sat_296` reduces short loss by 1.85990% and raw electric+gas by
0.18519 kWh with unchanged occupied-room tails. These retrospectively
identified strict short opportunities cannot be treated as deployed
policy selections, generalization, or full-day savings. The frozen
model's independent acceptance report is separate in
[holdout_report.json](results/holdout_report.json); its guard made no
switches and the acceptance gate failed. Therefore no prospective
long-followthrough branches were run; V68 remains unchanged.

[Blind summary](data/holdout/summary.json), [pair index](data/holdout/pair_index.json),
[exact trace compression checks](data/holdout/trace_artifacts.json),
[coverage report](data/holdout/coverage_report.json) and
[independent release audit](data/holdout/release_audit.json) preserve the
complete canonical pair stream, per-case reconstruction index, both
native and each measured candidate branch, full-room safety, raw meters,
selection probabilities, exact 243-float64 model inputs, and every
actual outcome. The canonical blind pair JSONL SHA is
`7e7acd610563b8ff6edd70c5edccb0ec848566cafa77d5976a8147350bf8c214`.
The release audit decodes 56 losslessly compressed trace artifacts and
verifies all 90 alternatives and 30 common states. No feature
quantization, no discarded model rows, no post-test fit.
