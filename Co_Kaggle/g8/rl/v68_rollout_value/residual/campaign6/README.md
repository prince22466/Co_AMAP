# Campaign 6 — factual continuation value, prospective action-value test

The full exact model input/target archives, model and measured audit traces are stored in checked ZIP parts. From the project root run `python residual/campaign6/unpack_artifacts.py` before using data or model links or reproducing the runs. See [artifact manifest](artifacts.json).

**Research only.** No V68 submission, common simulator, candidate generator,
transition function, or original dispatch safety policy is changed. The
instrumented copy observes the actual native first `_advance()` forecast and
first-step power/cost terms; the native parent follows V68 exactly. The
counterfactual branch executes just one different, already-native feasible
first action, then resumes V68's own causal feedback.

## The question

The earlier campaigns have few randomized, material, joint long-return
winners. Instead of learning only from the sparse binary qualification
labels, collect dense measured values on the original policy. The target is
the continuation of that policy, not the value of an arbitrary held command.

For a fixed endpoint e, let c_t = (c_E, c_C, c_D) be the actual
competition-weighted components obtained from the official local simulator.
Then the exact measured sum is:

```text
G_t(e) = c_t + G_(t+1)(e)
V_pi(s_(t+1)) = E[G_(t+1)(e) | causal state/forecast, policy V68]
Q_pi(s,a) = c_hat(s,a) + V_hat_pi(s_hat_(t+1)(s,a))
```

The candidate-value prediction under study is the measured-unit Q estimate
contrasted against the native candidate at the same state. The original 50-minute robust proxy is a
separate benchmark. V68's h>0 rollout recomputes demand/coasting by an
approximate continuation heuristic, not its full feedback controller; do
not combine its ten-step operating score with a tail starting after one
step, which would double-count nine steps. The first-step power terms are
native proxy features, not realized kWh or weighted component labels.

## Frozen panel

[Manifest](manifest.tsv): 10 fresh development case-days on stock layouts
1/2/4/7 and official previously generated development layouts 701/702.
Six of those cases additionally draw at most one common decision state,
using an independent 0.30 Bernoulli stream from the first eligible normal
decision after 8 warm ticks until the prespecified 128th tick. Select one
candidate uniformly from each half of the finite, proposed-distinct native
score menu (one if only one alternative). All attempts, sampled candidate
probabilities and duplicate gateway commands stay recorded. No model or
reward is read by this acquisition path. A zero-state or zero-alternative
case is not replaced.

The six blind cases cover known layout/new city, new layout/known city and
both new. Stock layouts 5/8 and official generated seed 904 are outside the
development layouts. 904 is a previously generated official public-procedure
geometry from the Campaign5 generator-only screen, not its simulated seed
906; it is the next-smallest screened geometry chosen on compute grounds,
not using a simulator outcome. All C6 reset dates/scenario pairs differ
from C2–5. Weather is from the organizer data. The blind city groups
Denver/Singapore/Minneapolis are not development cities. Known-layout and
known-city cohorts intentionally overlap one axis; report them separately.

All cases terminate at **fixed next-date 10:05** under the same official
simulator and pinned timestamp convention. At decision time, the known
countdown to that calendar cutoff is a feature. The actual future opening
is never an inference feature and does not determine the target cutoff.
The same complete path provides 10-step, 48-step (when complete), and fixed
endpoint targets. Invalid/missing next opening remains unknown, with actual
first later-day occupied opening/first hour reported only in diagnostics.
The 50-/240-minute targets are not rescaled to a different endpoint.

Same initial simulator state, all RNG streams and occupancy timestamps
must match each no-change fork and parent exactly. Native parent action
digests match a separate, pristine V68 policy at every tick. Candidate
local run/supply/recirculation/pressure/damper commands and modeled airflow/
valve requests are checked at gateway emission. Other AHUs are chosen by
the same controller and the actual shared-pump dispatch; the candidate's
own forecast is AHU-local, not a purported whole-building counterfactual
plant forecast. Any cross-AHU/tank coupling is an uncertainty/identification
problem exposed by the paired data, not a fabricated feature.

## Inputs and outputs

[Schema](schema.json) lists four **exclusive** learner input arrays.
Use only these arrays.

- `global_features`: causal countdown, time/schedule, occupancy headcount
  reading with validity, weather now, observed tank/previous tank command,
  physical counts, inferred holiday/service state, previous issued command
  summaries. No weather-station/city/building ID.
- `building_zone_features`: ragged complete-building temperature sensors,
  current/idle model state, gain, memory, sigma, target bands, current weather,
  within-AHU area weights, previous commanded air/intercept/valve and
  validity. Focal-branch mask marks the AHU being compared; no future
  alternative actions for other AHUs are inventively extrapolated.
- `focal_zone_features`: per-zone native local state, comfort bands, demand,
  planned air/valve/damper and actual native first `_advance` next and
  free-next temperatures, supply and net/reheat powers for each corner.
- `candidate_features`: current feasible action's run, supply, recirc and peak,
  native first-step electricity/gas combined proxy coefficients and both
  corners' fan/chiller/pump/heat kW, operating, comfort and score proxies.
  The two correlated scenario forecasts are not two independent actual
  observations.

The native and challenger representation is identical, measured label
source and all provenance keys excluded from learning. The actual measured
gateway temperature at the next and next+1 calls is recorded **audit only**
to test forecast support/error. V68 documents a two-call command-response
sensor alignment; those sensor audits are not claimed to be true physical
plant transition labels. They may help diagnose forecast-domain mismatch,
but cannot enter candidate inference.

Every factual or challenger row contains the building-wide measured
`immediate` vector at t, `tail_10`, `tail_48`, `tail_end` from t+1 onward
(exclusive terminal index), `total_10`, `total_48`, `total_end` including
the immediate term, and explicit per-horizon step counts/null masks. The
reverse-suffix Bellman identity and direct measured sums are independently
checked. These remain **absolute measured weighted loss units**; only
paired differences in evaluation use one candidate-shared *measured
incumbent* denominator. Other AHUs with normal decisions at the same t
share a measured building return, so use equal case→tick→AHU weights
and independent layout and weather-city blocks; many adjacent ticks are
not independent buildings.

`factual.jsonl` contains native normal finite non-warning candidate emissions
after warmup. No emergency or forecast-warning candidates are learned;
future native tail includes all actual measured steps (including idle and
fallback steps). `pairs.jsonl` contains one row per distinct emitted
gateway challenger with embedded incumbent and challenger model rows,
paired normalized outcomes, raw absolute component/electric+gas/cold/hot
totals and worst occupied-room and opening-hour safety. Zero or duplicate
pairs are represented in the receipt. Each case retains the actual native
trace, actual observed sensor audit, sampled matched trace(s), and source
hashes. The separate train/blind assembler reconciles source, hashes,
per-step Bellman labels, first forecast equations, no-change trace parity,
matched occupancy/timestamp, actual gateway distinctness and safety.

## Execution

Example bounded native development collection in the existing cloud VM
(no blind data required by this command):

```bash
python residual/campaign6/run_campaign.py --repo /path/to/Co_AMAP \
  --stock /path/to/Co_AMAP/Co_Kaggle/g8/competition_material/Data \
  --campaign4-data /path/to/campaign4-generated-data \
  --campaign5-data /path/to/campaign5-generated-data \
  --out /tmp/c6 --phase train --workers 4
```

The generated data roots can be recreated using Campaign4 and Campaign5
prepare scripts and matching recorded geometry/generator source hashes. A
phase lock prevents duplicate runs; exact completed case receipts can be
reused on resumption, incomplete attempts preserved rather than substituted.
A generator worker lock bounds geometry memory. Use the same command with
`--phase holdout --frozen-model /path/to/frozen/model.json` only after all
model choices, scales, support and acceptance rules freeze. The collector
does not load the learned model; the runner records its prelaunch SHA.
Do not start a blind run if the train-only decision to proceed fails.

Synthetic/static tests (no simulation):

```bash
python -m unittest discover -s residual/campaign6 -p 'test_dense.py' -v
```

## Acceptance and interpretation

Fit causal native continuation targets before any blind labels; hold out
entire layout and city groups from OOF model fitting, weighting to avoid
AHU/tick/source leakage. Compare clock/weather-only, zero-difference,
native raw and development-only calibrated scalar baselines separately
from learned component MAE, counterfactual sign/rank and decision regret.
Native forecast-domain input is not a perfectly observed next state.
Test plausible support using actual native/paired development outcomes,
with frozen abstention when unsupported. Do not equate on-policy value
MAE with causal candidate ranking.

Model-selection and calibration must use only development data. If paired
development lacks support/headroom across independent layouts, report that
rather than adjusting thresholds on the blind panel. A genuine isolated
ranking/MAE win is not a closed-loop controller win. Before even considering
promotion, require positive measured material joint reductions in the
independent paired panel, no increase in discomfort/cold or hot room tail
or next-opening safety, and actual changed actions. Any later repeated
multi-action controller evaluation must be a separate causal policy study
with fresh full 8,640-step paired episodes and unchanged legal constraints.

### Optional exact corpus compression

`pack_factual.py pack factual.jsonl factual.packed.xz --receipt pack.json`
deduplicates whole-building context per native tick, shared schema metadata,
and only exactly equal focal columns; XZ/gzip is then ordinary lossless
compression. The decoder
`pack_factual.py unpack factual.packed.xz restored.jsonl` verifies original
row count, byte length and SHA-256 before publishing reconstructed canonical
JSONL. There is no float downcast, training row omission or change to
model input. The verified development smoke can round-trip byte-for-byte.
For resource-bounded research publication, retain raw source/receipt hashes
and exact reproducible simulator commands together with the actual
float64 transformed training arrays; a derived feature cache is not claimed
to replace or reconstruct the raw source stream.

### Reproducing the research release

`stage_data.py --panel RUN/train --combined RUN/train-combined --split train
--out data/train` checks the frozen manifest, every complete raw receipt and
Bellman/forecast/paired-safety labels before preparing the smaller release.
It preserves per-case exact gzip measurement/comfort trace, native/paired
sensor/weather audits, canonical measured pairs, full receipt and raw factual
source hashes, canonical row order, exact byte length and verified case
counts. `trace_artifacts.json` maps every compressed audit to its original
SHA-256 and length. Decode with ordinary gzip and check that receipt before
using. `raw_factual_index.json` identifies the original full exact causal
factual stream and its reconstruction order; the repeated raw factual JSONL
can be regenerated using the official simulator and manifest above. The
model's `factual_features_float64.npz`/manifest separately preserves all
actual transformed learner input and target rows without downcasting, not
an invertible copy of the omitted redundant raw context.

`python audit_release.py --data data/train --split train` independently
matches every archived measured target head (including explicit unavailable
horizon masks) to retained weighted native traces, and verifies all paired
raw meter/comfort and sensor evidence, exact trace checksums, frozen
manifest, and source row count/order. The same command with the held-out
directory and split is a post-freeze data-only audit. It does not refit
the learner or claim it recovered omitted unpooled raw inputs.
