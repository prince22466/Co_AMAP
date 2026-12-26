# V73 action-conditioned thermal predictor — known FIT research only

This separate observational prediction experiment uses exactly the nine existing
21-day corrected-V71 FIT captures (54,432 decisions, 417,174 complete room targets).
No simulator reruns, new control actions, CAL/fresh/independent data, or model
promotion. Preregistered form and gate in protocol.json. Temperature prediction
of a historically issued action is not causal evidence for untaken controls.

## Exact timing and input/output
The physical room state advances one simulation solve after a command, but
the public VAV sensor holds the pre-solve temperature, so command t affects
public measured room T at t+2 (10-minute observable horizon), not t+1.
Capture receipts verified every actual emitted action; previous1 at t+1 equals
previous2 at t+2. The offline join reconstructs candidate command t exclusively
from those prior-command slots. No other future-state or true future occupancy
features enter the model. At runtime the action must be an explicit candidate,
not a future observed actuator array.

Model inputs: public causal room temperatures/clock/weather, native current
and idle forecasts, gain/memory/sigma/slab, geometry, public tank and aggregate
headcount, preceding emitted commands, the proposed normalized room/AHU/
shared-water commands, stock-floor/cap-aware physical projections, and
optional frozen causal V72 occupancy count estimates.
Output: predicted measured-room temperature K at t+2, represented as a learned
residual on a native-inspired physical approximation. Native current forecast
t+1 and idle forecast t+2 when actual AHU off/valve zero are directly available
in the archive; exact native action-specific t+2 forecast is not archived.
The generalized physical approximation here is deliberately not called native.

Whole-climate/weather-group leave-one-out with four FIT buildings used for fit,
two different FIT buildings from the remaining climates for diagnostic interval
quantile, and three whole-weather/climate buildings for outer FIT validation.
The two diagnostic cases are not the original CAL role. All hyperparameters
and the conjunctive development-refit gate were fixed in advance.

## Verified OOF results (lower error is better)

| Model | All MAE K | All p90 K | All p95 K |
| --- | ---: | ---: | ---: |
| Sensor persistence | .09051 | .11646 | see metrics |
| Native-inspired action approximation | .02870 | .04595 | .07996 |
| Ridge thermal residual | .05151 | .10610 | see metrics |
| Ridge + causal V72 | .05150 | .10614 | see metrics |
| HGB + causal V72 residual | .01905 | .04022 | .08768 |

The all-action idle reference is a counterfactual and NOT comparable to the
actually operated nonzero commands; on genuine unforced steps it is exact
native idle. HGB improves mean error by 33.6% over the approximate action model,
but >2 K errors increase 2→4 and the p95 worsens. Active airflow MAE improves
.04041→.03729 K but p90 worsens .08557→.10992 K.

Passive, actual AHU off and valve zero (not hypothetical off policy):

| Held FIT climate | n | Native idle MAE→HGB MAE K | Native idle p90→HGB p90 K | HGB signed bias K | Nominal 90% interval coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fairbanks | 94,836 | .02698→.00944 | .03461→.01450 | -.00168 | 91% |
| Phoenix | 95,295 | .02540→.01097 | .04172→.02308 | +.00152 | 86% |
| Singapore | 89,275 | .01600→.00974 | .02502→.02090 | +.00194 | 96% |

Command-derived active reheat (estimated effective water flow, not raw meter):
Fairbanks 36,915 room steps, MAE .05960→.07497, p90 .12375→.17692, HGB
bias +.04927 K (overoptimistic heat). Phoenix 6,904 steps, MAE .12654→.07358,
p90 .25960→.17762, bias -.02894 K. Singapore 1 row, no meaningful support.
Aggregate modeled cooling without reheat MAE .02622→.02003 K but Phoenix
p90 .04924→.05144. Fairbanks full-climate p90 .04927→.06970, independently
failing the preregistered gate. HGB interval coverage 82.6% overall, 65.2%
active airflow, 31.4% effective reheat (nominal 90% training residual diagnostic,
not calibrated under climate shift).

All model variants FAIL the conjunctive promotion gate. No development refit,
no deployment selection, no control claim. Passive-only evidence is promising
across all three withheld FIT climates on observed action records; recommend a
separate prospectively registered passive retention experiment with explicit
uncertainty/rejection tests. Do not select or refit this experiment post hoc.

## Real baseline passive retention
Five-minute passive drift from sensor t+1 to t+2 is an offline outcome, never
a model input. With actual AHU and local valve off, previous AHU/valve also off,
and zero publicly observed building headcount, average measured drift across
FIT traces by estimated indoor-to-outdoor gap:
- outdoor colder by >10 K: -.04157 K/5 min (53,347 room ticks), 99.2% toward outdoor;
- outdoor colder by 2–10 K: -.02242 K/5 min;
- outdoor hotter by 2–10 K: +.02279 K/5 min;
- outdoor hotter by >10 K: +.02474 K/5 min.
When previous and current local commands are off but public building headcount
positive, the 2–10 K colder-outside bin instead averages +.05070 K/5 min.
These are conditional observations, not heat-retention guarantees. Indoor
gains, slab and weather vary jointly, the presence signal is building-level,
and averages cannot be multiplied indefinitely to size a preheat plan.

## Cost/dispatch limitations
All nine long FIT captures have the causal commands and thermal observations,
but not complete aligned raw meter labels. Six separate four-day prefixes
have official whole-building weighted energy/carbon receipts and raw meter
aggregate records. They do not identify per-room or incremental action cost.
A true early-preheat economic MPC experiment must collect actual varied
actions, exact candidate native reference forecasts and delayed temperature,
aggregate meters/utility weights, later reopening comfort, and terminal slab/
tank state. Hour-dependent tariff alone is insufficient to validate savings.

## Files
Use Python 3.12/sklearn 1.8.0. Run pilot.py with authorized known FIT index and
frozen V72 FIT cache root. It regenerates model diagnostics and the nine
held-climate evaluation joblib checkpoints. verify_pilot.py replays all nine
local-generated, hash-pinned checkpoints WITHOUT fitting; one synthetic
causal/physical feature test passes and 2,595 metric cells/interval quantiles
reproduce exactly with thread count pinned. No raw feature rows, validation
predictions, room identities or private traces are included. These checkpoints
are evaluation artifacts, not deployed weights; only deserialize trusted
hash-verified joblib files.

## Repository handoff scope
This published source/aggregate handoff intentionally excludes the nine binary
OOF evaluation checkpoint files (no deployed weights existed). Their original
SHA-256 identities are recorded in `ORIGINAL_FILES.sha256`. The source and
aggregate records are preserved; run `pilot.py` on the separately authorized
FIT inputs to regenerate the evaluation checkpoints before `verify_pilot.py`.
