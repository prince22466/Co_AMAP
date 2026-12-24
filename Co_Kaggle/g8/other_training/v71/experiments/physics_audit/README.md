# Independent V71 physics review — reproducible addendum

Pinned optimized notebook e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23 is the experimental V72 development parent. Its storage source is 5be3c276674999781bb67610f5cb754126b21dfff15870724d0304378fac317c. This audit is not fresh closed-loop performance evidence or a recommendation to promote V71. Rejected context variant cc6026cd861fc5084a48f62ec509e2b215e9fd410935109d05548a7ffd5fa6e9 has storage source a9ac8429925c1812e786496a9781df16168a2b0e4b386a3ca31231add909a4fd. Neither source modified. No simulator reset/step or training. No V72 data/validation/acceptance labels or private truth.

## Exact native float32 gate

The candidate's `_v71_native` was independently extracted from the exact pinned source via AST. For each of four legal native ranges (water tank310–350K, pressure0–20bar, valve0–1, SAT285–305K), pass 10,003 deterministic normalized float32 scalars (a 10,001-point grid and the immediately inward float32 neighbors of the endpoints) to the organizer's actual `BoundedActionNormalizer.setpoint_value`, then assign to **actual protobuf `SingleActionRequest.continuous_value`, serialize and parse**. Compare native float32 bits to candidate arithmetic. All 40,012 compared values match bit-exactly, max absolute difference zero. This confirms packing implementation on the tested numeric grid, not all control behavior, heat delivery, or arbitrary legal metadata. The receipt pins organizer normalizer, proto definition, generated pb2, candidate source and NumPy version.

## Rejected contextual reserve logic

In exact context variant `storage_optimizer.py`, `_profile_support` lines333–361, especially348–352:

```python
up = comfort_high - max(current, idle) - err
down = min(current, idle) - comfort_low - err
reserve = max(0, min(max_step0_dev, max(up, down)))
# direction is then +1 low-risk only, -1 high-risk only, else 0
reserve = 0 if low_risk and high_risk else reserve
```

When direction is 0 and neither side is immediately classified at risk, both signs of thermal dose error remain permitted; the reserve must use `min(up, down)`, not `max`. For comfort band294–297K, current=idle=294.03K, sigma and empirical error=.005K, base_margin=.018K, upper slack=2.965K, lower slack=.025K. Actual pinned function returns direction0, reserve=.12K, **4.8×** the available symmetric slack; e.g., perturbation −.10K is admitted by that budget although it can breach lower comfort. A valid mathematical reserve convention is `max(0,min(max_step0_dev, 0 if both_risk else up if direction>0 else down if direction<0 else min(up,down)))`; preserve support/propagation/actual comfort tests too. Four mocked source-method cases (symmetric, cold-directional, hot-directional, both-risk) are included. This is a source-level defect in the rejected candidate, **not** a measured closed-loop excursion from this fixture, and not a patch to the selected e119 policy.

## Causal area-weighted return residual provenance

Only the six exact allowlisted episodes from prior exposed V70 `manifest.json` train/validation stock (four fit: layouts1,2 Fairbanks/Phoenix; two old calibration: layout4 Fairbanks/Phoenix) are used. The old validation is now exposed development, NOT V72 acceptance. Every complete archived NPZ is SHA-verified before use; no label arrays are decoded/read. Archived row metadata, canonical row SHA, exact NPZ SHA, relative path, dates, AHU counts and full summary are included in `audit_receipt.json`; no feature arrays or occupancy labels are redistributed. File index full SHA31cfd2fbfd81d190f0b49d9d5b0f9df7d8f524939dd18a9d47191ee46994bf1c. Each time pair is consecutive5min; every selected per-room current forecast, next measured and area feature is valid. For the pinned timing, current predicted room true state at decision t and **next gateway room measured at t+1** represent comparable previous-solve-input temperature. Calculate the absolute area-weighted residual per AHU:

```
e(t,h) = |Σ_i area_i × (measured_i(t+1) − current_pred_i(t)) / Σ_i area_i|
E(t) = max_h e(t,h)
```

No cancellation across AHUs in simultaneous maximum. Signed residual cancels appropriately *within* the physical area-weighted return average. This is return temperature proxy error, not actual delivered SAT error, roomwise error guarantee, or empirical gain certificate.

| Group | Quantity | n | p95 K | p99 K | max K |
|---|---|---:|---:|---:|---:|
| Exposed old FIT | AHU residual |22438|.027937|.130644|.599719|
| Exposed old CAL | AHU residual |10356|.011957|.027089|.391399|
| Exposed old FIT | simultaneous all-AHU max |3452|.047286|.284723|.599719|
| Exposed old CAL | simultaneous all-AHU max |1726|.016680|.033500|.391399|
| FIT | ordinary tick (exclude startup thermal_steps≤3, schedule flip now or prior2 ticks, skip_adapt) |3367|.038411|.120306|.446151|
| CAL | ordinary tick |1684|.015004|.023093|.045166|

The rejected context research used .60K upward rounded fit maximum as an empirical return-support prior. The six cases support a useful calibration diagnostic but cannot guarantee unseen layouts, climates, timing, actual entering-air interval, or future occupancy. Smaller rolling recent error can miss rare opening/transition tails. The receipt also reports pre-opening/high-risk versus all-room-stable/unstable ordinary strata; these are context diagnostics, not tuned city rules. Physical service risk, non-expansive native target rejoin, actual native float32, thermal inventory and independent paired evaluation remain separate requirements.

## Reproduce

Run in the existing pinned competition simulator environment (no simulator itself starts). Use exact paths to copied/archived candidate source files and previous stock archive index. Reproducible source and receipt are bundled here; large old raw archives stay local and are not included. For example, use the exact historical checkout and old exposed feature archive locally:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B reproduce_audit.py \
  --repo "$HISTORICAL_REPO" \
  --optimized-source "$V71_SOURCE" \
  --context-source "$CONTEXT_SOURCE" \
  --index "$OLD_STOCK_INDEX" \
  --data-root "$OLD_STOCK_DATA" \
  --out replay_receipt.json
```

`reproduce_audit.py` strictly verifies expected hashes and explicitly refuses any other stock-index rows. `audit_receipt.json` is the actual new receipt from this command. No source or threshold was altered after reading result. The selected e119 has extremely small reserve (about .001K), so matching the numeric normalization and accounting an actual retained inventory does not imply meaningful improvement or a safe deployment. The signed defect is in the separately rejected variant only.
