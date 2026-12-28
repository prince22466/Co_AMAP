# V77: adapt the last few cooling decisions around first arrival

**Experimental; not yet a replacement for V76.** [The submission notebook](../../submissions/submission-nb%20-%20Version%2077.ipynb) starts from the optimized [V76](../../submissions/submission-nb%20-%20Version%2076.ipynb). The change is specific: on an AHU V76 already runs for dry cooling, can we allocate its air to avoid a short hot rebound around opening? This is not a new whole-building controller, an RL policy, a new occupancy classifier, or a claim that opening earlier always helps.

### Why change this part?

The matched Singapore 7 pilot ([experiment environment and records, PR #314](https://github.com/prince22466/Co_AMAP/pull/314)) found that almost all of V76’s first-30-minute opening discomfort came in the first two scored intervals. Astra got some openings more comfortable, but its earlier cooling also cost energy. This is one building, not a population-wide finding. V76 already has a thermal model, pending-command compensation, recovery planning and first-room protections. Rather than moving those clocks, V77 learns their remaining signed temperature error around each building’s *observed* first arrival.

### What changes in a five-minute callback?

1. **Find the opening on this building’s clock.** Record the first zero-to-positive *building* headcount after at least three observed vacant intervals, at most once per local day. A late start or starting with occupants already present is not a training opening. Store up to five completed events per weekday/weekend class. Before a new arrival, use the median time of the last three comparable events (or fewer if necessary); if their spread exceeds 30 minutes, abstain until an arrival is actually observed. A qualified first arrival overrides the estimate immediately. If the day starts occupied or vacancy was too short to establish a genuine opening, previous opening evidence cannot trigger an action after that observation. No opening hour, building ID, climate name or room type is baked in.
2. **Measure the local forecast miss.** For the action actually committed at request k, predict the post-action room temperature as `(idle + gain × intercept) / (1 + gain × airflow)` using V76’s existing pending-compensated state. Its scorer timestamp is k+1; the matching *public room thermometer* arrives at request k+2. Queue that prediction, then compute observed minus predicted temperature. Accumulate at most one sample per phase and room per opening, not one independent event per room. Only dry-room samples are eligible. Earlier openings in similar outdoor temperature and with a similar measured five-minute room-temperature slope receive more weight. A signed mean minus between-event spread, shrunk toward zero, produces a bounded estimate of *positive* error. This is empirical shrinkage, not a calibrated confidence interval.
3. **Compare resource allocation, not opening times alone.** In a narrow window around the estimated/observed event and only with positive prior evidence, compare native dampers, a shift toward at-risk rooms, a half shift, and holding/tapering the previous local cooling allocation. Prefer redistribution from rooms with thermal slack; if the allocation needs additional total air, include its estimated marginal fan/compressor electricity. After the first action, score all alternatives against the same native continuation at 5/10/15 minutes. Keep native AHU switching, fan pressure, supply temperature, recirculation, room valves and water commands. Existing room urgency is advisory, never a vacancy label.
4. **Abstain rather than manufacture a win.** Drop candidates if the quantized command exceeds the AHU airflow ceiling, increases modeled cold excursion in any room or hot excursion in a non-target room, fails to improve worst target-room hot risk, or does not beat the native cost proxy. Flush, emergency, shutdown, heating, holiday, empty-building veto, storage/planner abstention, incomplete mappings and unsupported cases are left to V76. A fresh building has no completed donor opening, so V77 cannot change its first opening. If the native AHU is off, V77 cannot switch it on. The physical gain, memory, occupancy, and actual-plant models are not retrained.

The cost contrast is a **local surrogate** (occupied-room temperature risk over three steps plus the first interval’s marginal electric cost/carbon proxy at native AHU settings). It is not the measured competition loss and does not prove lower energy. All numerical safeguards and bandwidths are global experimental choices; the arrival times, room residuals, confidence and choices are learned per building. Current scope is first arrival and *hot-side* rebound only. It does not infer a separate opening time for every individual room, address same-day reopenings, or solve cold opening failures.

### What has been tested?

On **950** identical public inputs from Singapore 7, shadow V77 proposed **14 AHU changes in six five-minute decisions**. The first live difference was step **575** (Tuesday 05:55), after Monday supplied one observed opening: V77 changed ten dampers and no other command. For that first change only, its proxy predicted **0.024 K less worst hot excursion over 15 minutes at the cost of 0.033 kWh more AHU electricity in the first interval**. This is the tradeoff to test, not a measured comfort or energy win. Timings for both implementations are recorded in the shadow receipt; these short local callbacks do not establish a hosted speedup or a full-episode runtime.

- Fourteen deterministic tests (five review regressions in addition to the original nine): sensor lag, no fitting the current event or hypothetical actions, shifted hours, no extra evidence from duplicating room rows, weekday/weekend separation, missing time, warm/cold context and changing weather, bounded history, transaction independence and float32-emittable damper bounds. Extra cases check midnight and too-short vacancy, off-grid/nonfinite observations, next-hour and day-boundary weights, zero-native-air diagnostics, and inherited safety/custom recirculation limits.
- [Shadow receipt](receipt-shadow.json): both notebook policies receive identical archived public readings. Frozen V76 must reproduce every recorded command exactly; V77 evaluates candidates but commits native, so no feedback mismatch accumulates. Counts of eligible proposals are **not** successes. Candidate contrasts are the model’s estimates relative to native, not observations; a missing hold/taper row means no nonzero eligible proposal of that kind reached that diagnostic.
- [Action-emitting receipt](receipt-live.json): repeat with the normal V77 policy. Compare actual emitted commands through the **first** divergence, then stop; it would be invalid to reuse the rest of V76’s observation sequence as if it were the consequence of the changed action. Both receipts use the real notebook’s `TransferPolicy.get_action` callback. No new physical simulator step, Kaggle score, or raw experiment trace is published.
- Timings are local callback-only diagnostics for these short archived inputs, not an end-to-end competition runtime. Disabled/emergency paths, all native scores, and the original experiment remain available in V76. V77 keeps a fixed number of events and room vectors; it does not add whole-day plans or training to a callback.

### Independent review: corrections and regression evidence

Reviewed the submitted [first V77 head](https://github.com/prince22466/Co_AMAP/commit/6c1054a653d68b00a74292439a88fd3c4b6f7f50), not just its README:

- **Inherited native veto (high):** if a storage fault was already latched, V76's optional planner abstained but V77 still reallocated air. At the same archived request 575, with the fault explicitly injected in both policies, the old V77 changed ten dampers; the corrected V77 changed **zero**. See [before](receipt-fault-before.json) and [after](receipt-fault-after.json). This is a deliberately injected software fault, not a fault observed in the original Singapore run. The overlay now also respects native empty-building, invalid recovery and incomplete-map vetoes.
- **False first arrival (medium):** the old logic excluded an unsupported event from *training* but still aligned earlier forecasts to it. A synthetic occupied-at-midnight trace with one completed donor yielded a spurious 0.25 K correction; the same happened after only one empty reading. These cases now produce no opening forecast. Discontinuous, off-five-minute-grid and nonfinite temperature inputs fail closed.
- **Electricity scoring (medium):** the action requested at 05:55 is scored starting at 06:00. The old overlay used 05:55's rate. The corrected overlay advances exactly one public five-minute slot before choosing the hour and weekday/weekend, including midnight/week rollover. For the three-AHU weekday fixture this changes the normalized electricity weight from 0.0007240651 to 0.0007457031 per kW. The inherited tariff model is still a proxy; it does not reconstruct date-specific US tariff holidays from weekday-only inputs.
- **Equipment and diagnostics (lower severity):** use the building's configured recirculation cap rather than always clipping to 70%; a legal 80% command on a 90%-cap fixture is modeled as 80%. Compute diagnostic candidate kWh directly from its airflow so even an AHU with zero native airflow and a zero minimum damper has finite results.
- **Unchanged limits:** positive room-temperature corrections apply only to already-running, dry-cooling AHUs; no fixed start-time, new equipment enable, hidden occupancy label or live reward was added. One donor is admissible but is not proof of generalization. Real comfort, total loss and hosted runtime remain unevaluated for the corrected policy.

To reproduce the fault comparison, repeat the public replay below with `--steps 576 --live-first --test-storage-fault-step 575`, first using the original V77 notebook at the linked head and then the rebuilt V77. Both comparisons use the same archived inputs and unchanged V76.

### Rebuild / reproduce

From the repository root, using the existing Python/NumPy environment:

```bash
python Co_Kaggle/g8/other_training/v77/build.py
python Co_Kaggle/g8/other_training/v77/test_opening.py -v
```

The builder refuses any base other than V76 SHA-256 `d57a4d15f30376e8aeb1dd1f4298648ecae141ee5722d60984c283f2e2af252f`. It inserts two uniquely anchored data-collection hooks and embeds `opening.py` in the same submission cell; no runtime imports from this research folder. A second build produced a byte-identical notebook.

The optional replay needs the organizer’s simulator dependencies/assets for public metadata plus the **V76 public** `agent_io` directory from experiment_1. It reads no reward, scoring diagnostics, room labels, Astra commands or private evaluator traces. Supply paths for your checkout:

```bash
D=Co_Kaggle/g8/other_training/v77
python "$D/replay_public.py" --repo "$PWD" --io "$V76_PUBLIC_IO" \
  --v76 "Co_Kaggle/g8/submissions/submission-nb - Version 76.ipynb" \
  --v77 "Co_Kaggle/g8/submissions/submission-nb - Version 77.ipynb" --steps 950
# repeat the same command with --live-first to test the first changed gateway command
```

### Promotion gate (not yet run)

Freeze this notebook before evaluation. Pair it against the pinned V76 on identical seeds, weather, occupancy and initial states for full **8,640-step** episodes; hold out whole buildings and climates and include hot, cold, mild, mixed and irregular-opening cases. Avoid using Singapore 7 as independent acceptance evidence. Report cold start separately from later days, opening-time prediction error and abstentions, 5/10/15/30-minute hot/cold excursions, false openings, pre-opening energy and rebound after opening. Report mean paired official total loss with building-level uncertainty, separate energy cost and carbon, aggregate occupied discomfort and worst occupied room excursion. Promote only for lower total loss, energy cost **and** carbon without worse aggregate or worst-room comfort; block on severe-case regression, invalid command, or timeout. Require paired full-episode runtime/p95 callback checks on both small and high-room-count buildings and the actual hosted timeout. If these conditions fail, keep V76.
