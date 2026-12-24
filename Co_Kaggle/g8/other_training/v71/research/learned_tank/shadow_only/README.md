# V71 tank-demand prediction and model-based retention research
**Not a replacement notebook or accepted controller.** The published
experimental V71 e119 notebook SHA256
e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23
is immutable. V72/V73 dependencies unchanged. This is a separate addendum,
not a new leaderboard result. **Neither supplied research notebook can
use a learned artifact for storage decisions.** The blank template has no
model; the calibrated shadow notebook predicts native heating requests
for diagnostics only and always returns an unsupported control forecast.

## Research question and evidence so far
Can a causal predictor of future native hot-water requests choose when to
retain actual sensible tank heat, with demonstrated physical contingency for
an earlier-than-expected request? The original V71 conservative physical
guard improves a very small amount in exposed Denver5 but has strict one-ULP
room regression; an independent cold 30-day case was exact V68 no-op, with
zero supported fall-rate samples. Thus even original V71 is experimental.

The first factual survival corpus has few independent heating starts
(seven FIT events), and the learned primary timing model failed simple
baselines/early-event criteria. A dedicated 11-case, 1728-step/case enriched
FIT collection was then registered and collected on exact V71. Native
pre-mutation proposals (selected actor only), actual issued commands and
physical coil/return/flow and pre/post tank are separately recorded, no
private room occupancy feature. The enriched primary model is a distinct
training artifact produced by the model owner; no unqualified artifact is
allowed to actuate merely because it was trained.

The dedicated 11-case FIT corpus contained 228 native idle-to-flow starts
(63 separated by at least 30 minutes), across ten independent scenario
groups. A 50-tree histogram gradient boosting model passed the blocked
FIT timing comparison, but its point estimates are not a physical
counterfactual heat-utility model. Frozen FIT artifact SHA256
4193cba2fefc7961017c26ce27ed3ca676ab41d5fe55cf9b32cbd6e84ab209d8.
One-time separate four-scenario Atlanta calibration (43 actual starts)
produced exact artifact SHA256
fcd5bc4f72f83fad02cf6fc9e2d22cdbd0caf3abf503cc65ac6428dba6dc6386.
**The standby-specific calibration failed:** calibrated macro Brier
0.05546 versus native 0.03387 and clock 0.04522 (lower better), despite
improved early event recall. All-idle calibrated Brier 0.04881 was still
slightly worse than native 0.04839. The learned delivered-heat auxiliary
also failed the FIT gate and no retained-utility risk model qualified.
This is a trained timing predictor, not evidence for more effective
tank control. See the model-owner exact FIT/CAL/independent receipts for
the full forecast-only comparison and subsequent independent status.

Critical auxiliary finding: for each of the 0.005 / 0.010 / 0.025 K scalar
positive-retention probes, only 81 eligible factual zero-gap cooling
anchors across five spells/four groups exist. Under the original
preregistered strict future-mutation/rollback/rate censor, 21 anchors from
two spells complete and zero have a useful rising-target rejoin or active-gap
service. Sixty anchors censor on future storage mutation/rollback.
Root-approved read-only alternate FIT ablation permits subsequent actual
emitted storage mutation while freezing the **recorded native proposal**
path; still censor actor replacement, changed/lost rate support and end or
horizon. All 60 previously censored anchors now complete, 81/81 across five
spells, **still zero useful rising rejoin, zero positive active-gap ticks**
for all three deltas. This is not a true unmodified closed-loop path:
recorded future native decisions were conditioned on the altered actual
trajectory. No model was trained, no control/risk expansion is authorized
by this diagnostic. The original protocol remains immutable; no CAL or
independent features/labels read by this ablation.

Exact executed script fit_native_path_censor_ablation.py SHA
aca23eca6d38650c09067beb34a03cf52ec8adf8748c4f9cffe32abe86d19483;
receipt fit_native_path_censor_ablation_receipt.json SHA
f61960ad2c51326b76f464ee568e6ff70b4a76f91e3a0ae87e172896bb672f4b.

## Dormant prototype A: one-shot learned utility + guarded setpoint
src/tank_optimizer.py implements a physically guarded one-dimensional
candidate action after native actor dispatch. A qualified causal prediction
would provide a calibrated lower useful-heat fraction/probability, upper
holding hours and upper expected positive active-gap ticks from fixed native
command-path labels; a maximum hypothetical training delta bounds application,
a frozen horizon bounds the spell. Missing/invalid/unqualified utility
prediction => exact published V71 fallback. No auxiliary support currently
qualifies this path; it remains a synthetic-tested design, not an actual
trained controller.

Maximize a conservative expected physical one-time acquisition benefit
C·incremental retained K·lower useful fraction minus actual expected extra
shell heat and any **positive** command-target shell billing disagreement,
never credit an accounting-only target change. Evaluate exact one-dimensional
reachability breakpoints and legal cap, quantize through float32 gateway and
actual native protobuf mapping, require physically increased stored heat for
all measured rate corners. No pump/valve/fan/comfort commands changed during
no-flow standby.

Hard broad-stock per-step active discrepancy bound uses exact e119 model
margin, water/room-gain bound, and entering air support. Expected cumulative
risk upper may relax the overconservative e119 18-tick reserve ONLY with
qualified auxiliary data; if actual early heating exceeds predicted
cumulative budget or a retained gap persists beyond frozen horizon, latch
future holds off and count strict violation, but continue mandatory bounded
active backup until natural rejoin. Probability is not future certainty.
After ONE learned retention admission at a factual zero-gap anchor,
always preserve the native future water targets (same-target nonexpansive
tank continuation and representable active valve compensation); no
mid-spell repeated retention or redecision/risk resetting outside the
fixed-native training label. Unknown/invalid physical support is explicit
sticky failure and real observation redispatch, no claim of safe immediate
physical convergence after losing observable state.

Synthetic test only, not a trained model or measured improvement:
a fictional calibrated prediction useful lower .95, holding upper 1h,
active-gap expectation upper .5, δ-label limit .025 K allows approximately
.02432 K packed retained difference (~.04236 kWh sensible heat in the
stock tank). Expected 18 active-gap ticks shrinks packed delta to
.0009766 K (~.00170 kWh original e119 scale). The synthetic immediate
uninterrupted active surprise compensates each physical tick with native
water target byte-identical but exceeds cumulative direct model budget and
latches further holding disabled. A strict closed-loop evaluator rejects
the cumulative failure. This does not prove any large risk or actual
building comfort safe.

## Dormant prototype B: primary admission proxy at original V71 cap
src/admission_only.py is separate, not combined with prototype A. If a
qualified primary predictor estimates next native positive-flow request
probability before a fixed horizon and restricted wait hours, substitute
only those two quantities for e119's handcrafted recurrence probability
and next-occupancy hours. This is a **demand proxy** for admission, not
calibrated learned heat utility. All original e119 floor-only legal/slew
checks, hard cumulative cap, actual state, active compensation and fault
latch remain exact. No higher stored-risk budget, no extension to high-
reference positive hold, no signed early cooldown. Unqualified predictor
falls back to precise V71. This ablation may be evaluated only if the
primary predictor actually qualifies, approved frozen candidate and
independent paired budget; not currently claimed as a learned result.

## Calibrated timing-only shadow (no actuation)
Both experimental wrappers support a causal predictor method that peeks
without mutating state in native decision, and commits exactly once per real
gateway decision after final V71 actor (including rollback). The separate
calibrated shadow adapter is implemented in src/shadow_adapter.py. Its
prediction method **always returns unsupported for control**, even when a
valid frame exists. The only diagnostic inference happens after the native
actor has selected its action; there is no speculative forecast. Actual
e119's own storage decisions remain intact. The failed heat/flow
auxiliaries and unsupported retained-utility/gap-risk predictors are not
evaluated or exposed by the shadow.

The bundled extractor captures the same causal fields as the original
passive FIT hook before native target bookkeeping, not post-dispatch
overwritten pending heat; it then reads selected native target bands and
native command from the final returned actor. It uses actual physical
gateway tank temperature separately from the native virtual reference
and actual issued predecessor commands, never future actions or private
heat/comfort/occupancy labels. A copied rollback actor's invalid frame is
discarded. Public geometry absence, invalid observations or a broken
five-minute history cause diagnostic abstention/reset. The bundler pins
all five original feature/inference sources and exact frozen calibrated
artifact bytes in a private namespace; no change to the original V71
controller's source prefix.

Artifact-containing diagnostic-only research notebook:
shadow_predictor_test.ipynb SHA256
6fae94ed071bff233f8eb466a5a6ce9ba26d539c1aa1b2c7fdc9d71beaadcf7e.
Its self-contained source payload shadow_predictor_bundle.py SHA256
005e1078060044296c300eb411610a1562fd0f1250e8dbda734ae3febf58fb17.
These are not a replacement or verified closed-loop controller. They were
only executed through synthetic organizer gateway fixtures, not a simulator
episode or independent control assessment.

## Validation and tests
- 15 actual shipped organizer-adapter/synthetic tests + four strict pure
  evaluator comparisons, all pass. Organizer tests execute exact two code
  cells with only relay transport intercepted, not a real submission.
  No-model and unsupported behavior byte-identical to e119; synthetic
  positive and high-reference physically changed target, quantization,
  training-label delta support, immediate max native flow backup, cumulative
  breach, fixed one-shot future path/horizon, invalid sensor, exact stateful
  final commit, unchanged primary physical cap/heuristic replacement checked.
- Five additional shadow-only organizer tests pass: 20/20 bit-exact
  feature rows compared with the passive original extractor in a valid
  public geometry; 22 exact V71 action vectors with 20 valid features
  and 16 native-idle monotone calibrated CDF predictions, invalid
  observations included; missing geometry gives six exact no-op
  decisions and no predictions; fabricated prior e119 held gap separates
  measured physical tank from native virtual reference and keeps action
  parity; forced rollback resets the captured frame and commits exactly
  once for the real-measurement redispatch. **24/24** combined tests pass
  (pure_test_receipt_calibrated_shadow.txt). These synthetic tests do not
  prove parity across all actual buildings or model prediction quality.
- Passive offline physical label helper in evaluation/tank_physical_capture.py
  (same bytes as dedicated FIT collector helper), four pure tests passed
  and integrated 11-case real FIT collection verified by collector owner.
  No extra mutable tank sensor call, solver step, RNG or policy input.
- evaluation/prepare_eval_lock.py refuses an unqualified artifact, pins
  exact notebooks/qualified artifact/ordered cases/source hashes.
  paired_tank_eval.py and compare_tank_pairs.py predeclare strict paired
  official E/C/D/loss and real heat ledger, full/aggregate opening plus every
  individual-room opening after a full vacant hour, zero unprotected/
  unverified/cumulative/expiry failure, terminal sensible inventory
  depletion-adjusted physical source heat, and genuine changed learned hold.
  No partial-score selection or threshold rounding. Registered independent
  cases are research prefixes, not 8640-step official acceptance.
  No evaluation lock or independent run for this unsupported prototype.

Pure tests from this directory (REPO is exact historical checkout):

    V71_REPO="$REPO" V71_CANDIDATE="/path/to/exact-published-V71.ipynb" V71_TANK_SURVIVAL_ROOT="/path/to/frozen-survival-sources" python -m unittest discover -s tests -p 'test_*.py' -v

Template rebuild:

    python src/build_experiment.py --base "/path/to/exact-published-V71.ipynb" --out "/tmp/v71-tank-template.ipynb"

Calibrated shadow rebuild (exact model owner artifact, no control):

    python src/bundle_shadow.py --source-root "/path/to/frozen-survival-sources" --artifact "/path/to/enriched-cal-run1/model.json" --artifact-sha fcd5bc4f72f83fad02cf6fc9e2d22cdbd0caf3abf503cc65ac6428dba6dc6386 --out "/tmp/v71-tank-shadow-bundle.py"
    python src/build_experiment.py --base "/path/to/exact-published-V71.ipynb" --predictor "/tmp/v71-tank-shadow-bundle.py" --out "/tmp/v71-tank-shadow.ipynb"

For exact ablation reproduction at the existing FIT evidence source path,
run the frozen FIT-only script with a fresh --out file. It verifies all
11 data/receipt/source/support pins and the original protocol counts
before computing the diagnostic-only change. The script explicitly refuses
other split IDs and reads no CAL or independent path.

## Future opportunity
See SEPARATE_READINESS_RESEARCH.md for a distinct causal experiment to
reduce needless high-target boiler readiness with genuine lower physical
tank temperature and robust signed first-active delivery support. Not
implemented or tested here. A cooler actual tank can require more flow
than maximum legal valve/pressure; no probability model can overcome that
physical feasibility constraint. Interventional labels must cover actual
matched closed-loop consequences, early service and next-opening rebound.
