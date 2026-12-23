# Zone-aware common-state value training

Campaign3 expands the earlier common-state campaign without changing V68 control or reusing its dates. All 18 new case-days in [the locked manifest](manifest.tsv) are stock public training-simulator layouts, not hidden buildings or unverified synthetic layouts: 12 fit cases crossing four layouts × Fairbanks/Atlanta/Phoenix and six untouched test cases crossing known layout/new city, unseen layout/known city, and unseen layout/new city. Up to five shared decision states per case and four distinct alternatives per state (maximum 240 fit / 120 test labels). The actual number may be smaller if the available finite action set or state activation is insufficient; every zero-case receipt is preserved.

The same [Campaign2 collector](../campaign2/README.md) is reused unchanged for family-stratified native sampling, one control fork per common state, independent first-action challenger forks, 50-minute outcomes, exact parent/no-op parity, actual gateway distinctness, occupancy/time matching, and original scalar/corner score receipts. Only **passive instrumentation** of the native score's first modeled advance is added to the temporary local notebook copy. It never uses true future information and never changes the rollout result. The pristine notebook validates every emitted action. Continuous decision-time data is supplied to the learned model; the location and layout IDs remain split metadata only.

## Ragged room feature contract

Each record still includes the existing 45 causal scalar features, seven compatibility features, original robust score and same-corner operating/terminal decomposition. It now adds:

- `zone_count`: number of actual rooms belonging to this AHU;
- `zone_mask`: a list of exactly that many ones. The saved data are ragged, with no synthetic empty-room values. A minibatch can pad and mask on its own;
- `zone_features`: 42 named arrays, each with `zone_count` entries and identical native physical room order.

The 16 **common-state** arrays are `current_K, idle_K, gain, memory, sigma, target_low_K, target_high_K, comfort_low_K, comfort_high_K, rollout_low_K, rollout_high_K, vacant_inferred, area_weight, demand, lower_demand, safe_margin_K`. Bounds that are AHU-wide scalars are explicitly broadcast to each real room. Vacancy is V68's own inferred state, never actual private room occupancy. Gain, memory, sigma and demand are the original controller's quantities/units.

The 6 **projected candidate command** arrays are `air_inc,air_alt,valve_inc,valve_alt,damper_inc,damper_alt`. Air is native heat-capacity airflow (not raw device energy). Valve and damper are native normalized actuator quantities after V68's projection.

The 20 **modeled corner** arrays are `next_K`, `free_next_K`, `net_heat_kw`, `reheat_kw` and `supply_K`, each suffixed `_inc_c0`, `_inc_c1`, `_alt_c0`, or `_alt_c1`. Here c0/c1 are the same two uncertainty corners as the original robust score, not realized future weather. The first modeled `_advance` temperature and free-state outputs are observed directly. The native net room heat is intercept minus air times the modeled next temperature, and the reheat term is intercept minus air times modeled supply temperature; these derived subtractions can exhibit floating-point roundoff. None is a measured future temperature, room occupancy, or meter value. A permutation-invariant room model can learn pooled context and relative physical action effects without fixed room order or building identity.

[The assembler](assemble_zones.py) verifies every room array's finite lengths/order, mask, native thermal identity, original aggregated air/valve totals, unchanged state/room context and incumbent corner quantities across alternatives, and fresh same-city date intervals relative to the earlier campaign. The previous common-state component/receipt checks still apply.

## Reproduce

From the project directory containing `train.py`:

```bash
python residual/campaign3/run_campaign.py --repo "$(git rev-parse --show-toplevel)" --workers 4 --out /tmp/zone-campaign
python -m unittest discover -s residual/campaign3 -p test_zones.py
```

Local Linux CPU, same recorded simulator package versions. The runner caps independent process workers and fails closed on a missed/failed planned case; it records per-case logs and exit status. Training labels are 50-minute actual weighted component advantages after a single changed first action, not deployment returns. Full 4-hour/next-opening/no-regressions and 8,640-step policy tests remain necessary before using a learned controller.

See [frozen model results](MODEL_RESULTS.md). The published dataset and larger result files are gzip-compressed losslessly; run `python residual/campaign3/unpack_artifacts.py` before using the provided scripts.
