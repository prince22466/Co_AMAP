# V73 closed-loop vacancy feedback failure (V74 diagnosis)

Research only. Phoenix04 is a previously used development FIT case, not held-out evidence.
The instrumented actual physical simulator entry point reproduced all 2,340 checked
observation/action hashes per V72 and corrected V73 arm. The notebooks and exact hashes
are identified in [aggregate.json](aggregate.json). Occupancy truth is read by the
evaluator only after selecting the action; neither diagnostic notebook/policy receives it.

## What happened

- Historical physical traces contain three occupied room-temperature deteriorations
  over 0.5 K, all in room 7 of one eight-room AHU. V73 adds two >2 K violations:
  2.280 K and 2.390 K at steps 2328–2329, plus 0.808 K at 2331.
  The first V73 vs V72 action difference elsewhere in the trajectory was step 1156.
- V73 target changes at 2323–2324 alter actual command fractions and thus thermal
  innovation/history fed back to V72's frozen occupancy estimator. At 2325 the V73
  vacancy permissions include rooms 2 and 7 (V72 only room 7), with room 2 temperature
  ~1.194 K lower. It is not proof of any unobserved ground-truth causal sequence.
- At step 2328, the currently occupied room 7 receives a false vacant permission in
  V73 but not V72. In V73 native dispatch chooses candidate **p10**, just as V72;
  there is no evidence an alternative MPC candidate won on price at this event.
  V73 emits minimum damper/zero reheat, despite its no-HVAC idle temperature
  forecast 291.604 K (comfort lower bound 294 K) and +60-minute occupancy
  marginal 0.827. V72's native p10 provides roughly 4.4× the modeled airflow
  and positive reheat. This is suppressed demand via vacancy gating, not proof
  of shared AHU capacity saturation, a changed SAT mode, or a tank problem.
- The V72 admission score is a separate reliability classifier, not the calibrated
  probability that the room is vacant now and during the upcoming action.
  At step 2328 V73's score is 0.951 vs admission threshold 0.935; old vacancy
  marginals are only 0.729 now and 0.737 for the action. Its separate V72 trajectory
  posterior gives current occupation probability 0.002 (expected count 0.002),
  so that posterior also misidentifies the current room. The +60-minute marginal
  is 0.827 occupied; this is a future/current conflict, not a contradiction in
  a single-time count distribution. The newer predictor does not repair the
  current vacancy error. All exact values are in the receipt.
- Disabling only V73's optional target layer on the same actor/observation state
  at 2328 emits exactly the same legal action as the original V73. The planner's
  positive score is not a service safeguard: the false vacancy permission has
  already reached native target construction, suppressing the demand needed
  by the V73 soft layer.
- At 2329 the room is false-vacant again and the optional target change is too
  small to restore service. At 2330 the vacancy clears; native emergency
  heating returns room 7 above comfort lower bound, then there is residual
  oscillation. Same-state and continuation probes distinguish these effects.

## Causal intervention probes (not deployable policies)

Starting from the original V73's exactly matched physical prefixes:
1. Disable the optional readiness layer for only step 2323: the vacancy choice
   five ticks later changes, and step 2328 temperature becomes 294.044 K
   (original 291.720 K). False vacancy still occurs at 2329.
2. Disable step 2324 only, or 2323–2324 both: both retain the material tail.
   The response is nonlinear; a simple monotonic target-gain retune is not supported.
3. At step 2328 only, veto every learned vacancy permission through the **controller**
   admission projection, preserving the underlying predictor output and ordinary
   dispatch. Step 2328 returns to 294.044 K; false vacancy resumes at 2329 once
   the intervention stops. This is direct matched-state evidence that the first
   cold event was driven by the admission decision, and the safeguard needs to be
   reconsidered on successive decisions. The intervention tick is intentionally
   picked post hoc for causal diagnosis. It is not proposed production logic.

All branches use pre-existing authorized FIT assets, exact native parent source and
actual simulator step rewards. The diagnostic probes intentionally do not claim a
campaign-wide or held-out improvement. Raw traces remain local.

## V74 engineering implications

1. **Distinguish uncertainty from permission to give up thermal service.**
   Keep occupancy model, calibrated outputs and uncertainty diagnostics unchanged.
   In controller projection, reliability admission should be a necessary but not
   sufficient condition to widen comfort. A first conservative ablation is to
   require corroboration from both old present and action-interval vacancy
   marginals. Reusing the reliability admission threshold as a minimum
   corroboration is a stricter engineering gate, not evidence that the old
   marginals share the reliability classifier's calibration. It could eliminate
   too many useful vacancy permissions: evaluate coverage, energy and carbon.
2. **Make vacancy widening conditional on physical recoverability.**
   Even if a room is probably vacant now, permit deep setback only if measured and
   forecast temperatures, realistic available heating/cooling capacity and
   observation/control lag show a credible return to occupied comfort. An
   anticipated occupied interval later is not the same as known current occupancy.
   Protect all potentially occupied rooms from large/rapid temperature excursions
   when a native widened band would suppress needed service. Make veto/rejoin
   hysteretic on thermal state, not anchored to known arrivals/tick numbers.
3. **Check the final physical action.** A tighter upstream band may redistribute
   shared airflow/reheat or affect observer state. Evaluate all rooms' native-
   relative service/tails, including untreated rooms, and use actual continuation
   outcomes. The inherited rollout maximizes first-step worst error; passing a
   max-over-room mask test alone is not protection for every room.
4. **Avoid uncontrolled estimator/controller feedback.** Generate candidate
   trajectory data under the actual accepted actions (never V72 baseline
   counterfactual action history), measure false vacancy persistence and abrupt
   changes after interventions. Prediction scores cannot substitute for measured
   control-performance outcomes.

### Regression/acceptance tests for a chosen correction
- Synthetic positive aggregate; old reliability score passes but old present/action
  vacancy marginals conflict. Verify original estimator outputs untouched and
  corrected **control permission** abstains from risky widening; no false new
  vacancy.
- Certain vacant and safely recoverable room: require exact native fallback/action
  when correction has no risk signal. Include cold and hot cases, mixed room loads
  on one AHU, missing thermal history and discontinuous observations.
- Repeated contradictory vacancy suggestions during an ongoing thermal excursion:
  do not resume wide setback before rejoin safety is supported. Preserve legal
  actuator ranges, native emergency safety and V71 storage transaction.
- Replay Phoenix04 from fresh policy state and first altered action. Confirm
  selected action history and compare actual occupied room tails (especially >2 K
  and >5 K crossings and opening intervals), separate E/C/D terms, and overall
  loss; do not score only the targeted room or five post-hoc events.
- Use the locked gate on all known development cases and independently held-out
  buildings/climates, no case-ID rules, no optimizer reselect based on this
  diagnostic failure exposure. A reduction in one known FIT tail is not
  independent validation or proof of lower energy and carbon.

## Reproduction files

`replay.py` is the diagnostic instrumentation and exact matched-prefix physical
simulator probe used to investigate the failure. It refers to the historical
local FIT corpus, benchmark archive and exact source notebooks; to reproduce in
another environment, point the paths at those identical inputs. It writes explicitly
private per-step local traces and checks original hashes before intervening.
`summarize.py` derives the compact aggregate receipt. Do not copy the intermediate
private JSON traces or raw occupancy labels into a PR.
